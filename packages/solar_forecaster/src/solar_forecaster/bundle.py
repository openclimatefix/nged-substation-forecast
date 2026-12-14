"""Load a bundle of Solar farm neural net v1: both stages' weights, standardisers, and constants.

The research code in the `nged-ml-research` git repo exports one bundle per monthly refit. The
bundle is a plain directory, described by its own `README.md`:

- `manifest.json`: the format version, the release number, the refit month and time, each stage's
  seeds, and the SHA-256 hash of every file;
- `config.json`: every constant of the recipe;
- `farms.json`: the solar farms, with each farm's location, H3 cell, and `power_scale_mw`;
- `components/solar_farm_nn_v1/weather_to_power/` and `components/solar_farm_nn_v1/calibrator/`:
  each stage's `columns.json`, `standardisers.json`, and `weights/seed<N>.npz`;
- `components/solar_farm_nn_v1/climatology/<time_series_id>.parquet`: each farm's climatology
  quantiles, which the forecast falls back on where no ENS run covers a half-hour.

`load_bundle` reads every file of the bundle once and returns a frozen `SolarBundle`, so nothing
downstream reads a file.
"""

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl
import torch
from contracts.common import DELIVERY_QUANTILES, quantile_label

BUNDLE_FORMAT_VERSION: Final[str] = "2"
"""The `bundle_format_version` this package reads; the manifest stores it as a string."""

SOLAR_FARM_NN_V1_KIND: Final[str] = "solar_farm_nn_v1"
"""The manifest's component `kind` of the one model this package implements."""

STAGE_NAMES: Final[tuple[str, str]] = ("weather_to_power", "calibrator")
"""The model's two stages, in the order the forecast runs them."""

SUMMARY_ORIGIN_OFFSET: Final[timedelta] = timedelta(hours=12)
"""The shortest lead after the weather run's 00 UTC initialisation that the model trained on.

The model's rows have leads strictly above 12 hours, so the first half-hour of a forecast from the
day's run, 12:30 UTC, has a lead of 12.5 hours."""

SUN_POSITION_OFFSET: Final[timedelta] = timedelta(minutes=-15)
"""The sun's position is taken at each half-hour's end label plus this offset: its midpoint."""

MAX_DAYLIGHT_APPARENT_ZENITH_DEG: Final[float] = 90.0
"""A half-hour is daylight when the sun's apparent zenith at its midpoint is below this angle."""

_SPA_CONSTANTS: Final[dict[str, float]] = {
    "temperature_c": 12.0,
    "delta_t_s": 67.0,
    "atmospheric_refraction_deg": 0.5667,
}
"""The constants `forecaster_common.sun_position` uses; the bundle must name the same ones."""

MEDIAN_INDEX: Final[int] = DELIVERY_QUANTILES.index(0.5)
"""The position of the median among the 13 delivery levels."""

WEATHER_TO_POWER_HEAD_PER_COMPONENT: Final[int] = 3
"""Each mixture component has a weight logit, a mean, and a log standard deviation."""

FEATURE_COLUMNS: Final[tuple[str, ...]] = (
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
    "ghi_sd",
    "temp_sd",
    "wind_sd",
    "pl_sd",
    "lead_scaled",
    "doy_sin",
    "doy_cos",
)
"""Every input column `solar_forecaster.inputs.build_inputs` can build from the weather and the sun.

A stage's `columns.json` may name these in any order."""

QUANTILE_INPUT_COLUMNS: Final[tuple[str, ...]] = (
    "q50_frac",
    *(
        f"off_q{round(level * 100):02d}"
        for position, level in enumerate(DELIVERY_QUANTILES)
        if position != MEDIAN_INDEX
    ),
)
"""The calibrator's inputs built from `weather_to_power`'s quantiles: the median, then each other
level's offset from the median, lowest level first (`off_q01` to `off_q99`)."""

CLIMATOLOGY_COLUMNS: Final[tuple[str, ...]] = tuple(
    quantile_label(level) for level in DELIVERY_QUANTILES
)
"""The climatology tables' quantile columns in megawatts, `p1` to `p99`."""

_MONTHS: Final[int] = 12
_HALF_HOURS_PER_DAY: Final[int] = 48


@dataclass(frozen=True)
class PhysicsConfig:
    """The physics-lite power, Faiman cell temperature, and Magnus humidity constants."""

    faiman_u0: float
    """Faiman's constant heat-loss coefficient, W m-2 K-1."""
    faiman_u1: float
    """Faiman's wind-dependent heat-loss coefficient, W m-2 K-1 per m/s."""
    temperature_coefficient_per_c: float
    """The fractional change of panel output per degree C of cell temperature."""
    reference_irradiance_w_m2: float
    reference_cell_temperature_c: float
    clip: tuple[float, float]
    """The physics-lite power's bounds, as a fraction of the farm's `power_scale_mw`."""
    magnus_a: float
    magnus_b_c: float


@dataclass(frozen=True)
class Stage:
    """One stage of the model: its input columns, standardisers, and each seed's weights."""

    columns: tuple[str, ...]
    """The stage's input columns, in the neural network's order."""
    mean: np.ndarray
    """Float64 standardiser mean, one per column."""
    std: np.ndarray
    """Float64 standardiser standard deviation, one per column, with the stage's floor applied."""
    seeds: tuple[int, ...]
    weights: tuple[dict[str, torch.Tensor], ...]
    """Each seed's tensors, keyed by their `state_dict` names, in `seeds` order."""
    quantile_cap: float
    """The upper bound on each seed's quantiles, as a fraction of `power_scale_mw`."""


@dataclass(frozen=True)
class MixtureConfig:
    """The constants that read `weather_to_power`'s mixture with `mixture_quantiles`."""

    mixture_components: int
    log_std_clamp: tuple[float, float]
    bisection_range: float
    bisection_steps: int


@dataclass(frozen=True)
class CalibratorConfig:
    """The constants of the calibrator's inputs and of its scale factors."""

    scale_range_log2: float
    """Each non-median level's distance from the median is scaled by 2^(this × tanh z)."""
    lead_divisor_hours: float
    day_of_year_divisor: float


@dataclass(frozen=True)
class SolarBundle:
    """Everything the forecast reads from one exported bundle of Solar farm neural net v1."""

    model_release: int
    """The release number that production gives the bundle's model, 0 if not a release."""
    research_commit: str
    refit_month: str
    refit_time_utc: datetime
    """The refit's look-ahead boundary, from the manifest: the training rows are at or before it,
    so the bundle's forecasts are honest only for origins at or after it."""
    farms: pl.DataFrame
    """One row per farm in `farm_index` order: `farm_index` (Int64), `time_series_id` (Int32),
    `h3_index` (Int64), `latitude`, `longitude`, `altitude_m`, `pressure_pa`, and
    `power_scale_mw` (Float64), and `unit` (String)."""
    weather_to_power: Stage
    calibrator: Stage
    mixture: MixtureConfig
    calibration: CalibratorConfig
    physics: PhysicsConfig
    trained_lead_hours: float
    """The longest lead after the weather run's initialisation that the model trained on."""
    climatology: pl.DataFrame
    """One row per (farm, month, half-hour of day): `time_series_id` (Int32), `month` (Int8, 1 to
    12, of the half-hour's UTC end label), `half_hour` (Int8, 0 for the period ending 00:30 UTC to
    47 for the period ending 00:00 UTC), and the `CLIMATOLOGY_COLUMNS` (Float64, megawatts)."""

    @property
    def quantile_cap(self) -> float:
        """Both stages' upper bound on the quantiles, as a fraction of `power_scale_mw`."""
        return self.weather_to_power.quantile_cap


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _check(*, name: str, found: object, expected: object) -> None:
    if found != expected:
        msg = f"bundle {name} is {found!r}; this package implements {expected!r}"
        raise ValueError(msg)


def _farms(*, entries: list[dict[str, Any]]) -> pl.DataFrame:
    farms = pl.DataFrame(
        {
            "farm_index": [entry["farm_index"] for entry in entries],
            "time_series_id": [entry["time_series_id"] for entry in entries],
            "h3_index": [entry["h3_cell"] for entry in entries],
            "latitude": [entry["latitude"] for entry in entries],
            "longitude": [entry["longitude"] for entry in entries],
            "altitude_m": [entry["altitude_m"] for entry in entries],
            "pressure_pa": [entry["pressure_pa"] for entry in entries],
            "power_scale_mw": [entry["power_scale_mw"] for entry in entries],
            "unit": [entry["unit"] for entry in entries],
        },
        schema={
            "farm_index": pl.Int64,
            "time_series_id": pl.Int32,
            "h3_index": pl.Int64,
            "latitude": pl.Float64,
            "longitude": pl.Float64,
            "altitude_m": pl.Float64,
            "pressure_pa": pl.Float64,
            "power_scale_mw": pl.Float64,
            "unit": pl.String,
        },
    )
    if farms["farm_index"].to_list() != list(range(farms.height)):
        msg = "farms.json must list the farms in farm_index order from 0"
        raise ValueError(msg)
    return farms


def _check_shared_constants(*, shared: dict[str, Any]) -> None:
    """Raise if a shared constant differs from the value the code implements."""
    _check(
        name="lead_hours.min_exclusive",
        found=shared["lead_hours"]["min_exclusive"],
        expected=SUMMARY_ORIGIN_OFFSET / timedelta(hours=1),
    )
    _check(
        name="sun_position.offset_minutes",
        found=shared["sun_position"]["offset_minutes"],
        expected=SUN_POSITION_OFFSET / timedelta(minutes=1),
    )
    _check(
        name="sun_position.spa",
        found=shared["sun_position"]["spa"],
        expected=_SPA_CONSTANTS,
    )
    _check(
        name="daylight.max_apparent_zenith_deg",
        found=shared["daylight"]["max_apparent_zenith_deg"],
        expected=MAX_DAYLIGHT_APPARENT_ZENITH_DEG,
    )


def _physics_config(*, shared: dict[str, Any]) -> PhysicsConfig:
    physics, magnus = shared["physics_lite"], shared["magnus"]
    return PhysicsConfig(
        faiman_u0=float(physics["faiman_u0"]),
        faiman_u1=float(physics["faiman_u1"]),
        temperature_coefficient_per_c=float(physics["temperature_coefficient_per_c"]),
        reference_irradiance_w_m2=float(physics["reference_irradiance_w_m2"]),
        reference_cell_temperature_c=float(physics["reference_cell_temperature_c"]),
        clip=(float(physics["clip"][0]), float(physics["clip"][1])),
        magnus_a=float(magnus["a"]),
        magnus_b_c=float(magnus["b_c"]),
    )


def _load_weights(
    *, directory: Path, seeds: tuple[int, ...]
) -> tuple[dict[str, torch.Tensor], ...]:
    weights = []
    for seed in seeds:
        path = directory / "weights" / f"seed{seed}.npz"
        if not path.is_file():
            msg = f"bundle has no weights file {path} for seed {seed}"
            raise ValueError(msg)
        with np.load(path) as arrays:
            weights.append({name: torch.from_numpy(arrays[name]) for name in arrays.files})
    return tuple(weights)


def _check_layers(
    *, stage_name: str, weights: dict[str, torch.Tensor], first: str, last: str,
    n_inputs: int, n_outputs: int,
) -> None:  # fmt: skip
    """Raise unless the first layer reads `n_inputs` columns and the last emits `n_outputs`."""
    for name in (f"{first}.weight", f"{last}.weight"):
        if name not in weights:
            msg = f"bundle {stage_name} weights have no tensor {name!r}"
            raise ValueError(msg)
    found = (weights[f"{first}.weight"].shape[1], weights[f"{last}.weight"].shape[0])
    _check(name=f"{stage_name} (inputs, outputs)", found=found, expected=(n_inputs, n_outputs))


def _stage(
    *, root: Path, component_dir: str, stage_name: str, seeds: list[int],
    std_floor: float | None, quantile_cap: float, allowed_columns: tuple[str, ...],
) -> Stage:  # fmt: skip
    directory = root / component_dir / stage_name
    columns = tuple(str(column["name"]) for column in _read_json(directory / "columns.json"))
    unknown = [column for column in columns if column not in allowed_columns]
    if unknown:
        msg = f"bundle {stage_name} reads column(s) {unknown} that this package cannot build"
        raise ValueError(msg)
    standardisers = _read_json(directory / "standardisers.json")
    mean = np.asarray(standardisers["mean"], dtype=np.float64)
    std = np.asarray(standardisers["std"], dtype=np.float64)
    if mean.shape != (len(columns),) or std.shape != (len(columns),):
        msg = f"bundle {stage_name} standardisers do not hold one value per column"
        raise ValueError(msg)
    # `weather_to_power`'s standard deviations have a floor; the calibrator's replace a zero by 1.
    std = np.maximum(std, std_floor) if std_floor is not None else np.where(std == 0.0, 1.0, std)
    return Stage(
        columns=columns,
        mean=mean,
        std=std,
        seeds=tuple(int(seed) for seed in seeds),
        weights=_load_weights(directory=directory, seeds=tuple(int(seed) for seed in seeds)),
        quantile_cap=quantile_cap,
    )


def _climatology(*, directory: Path, farms: pl.DataFrame) -> pl.DataFrame:
    """Read each farm's climatology table, and raise unless it holds every finite cell."""
    tables = []
    for time_series_id in farms["time_series_id"].to_list():
        table = pl.read_parquet(directory / f"{time_series_id}.parquet").select(
            pl.lit(time_series_id, dtype=pl.Int32).alias("time_series_id"),
            pl.col("month").cast(pl.Int8),
            pl.col("half_hour").cast(pl.Int8),
            *(pl.col(column).cast(pl.Float64) for column in CLIMATOLOGY_COLUMNS),
        )
        cells = set(table.select("month", "half_hour").iter_rows())
        expected = {
            (month, half_hour)
            for month in range(1, _MONTHS + 1)
            for half_hour in range(_HALF_HOURS_PER_DAY)
        }
        finite = table.select(pl.all_horizontal(pl.col(CLIMATOLOGY_COLUMNS).is_finite()).all())
        if table.height != len(expected) or cells != expected or not finite.item():
            msg = (
                f"bundle climatology for time series {time_series_id} must hold one finite row per"
                f" (month, half_hour), {len(expected)} rows in all"
            )
            raise ValueError(msg)
        tables.append(table)
    return pl.concat(tables)


def load_bundle(path: Path) -> SolarBundle:
    """Read an exported bundle of Solar farm neural net v1.

    Args:
        path: The bundle directory, holding `manifest.json`.

    Returns:
        The bundle's constants, farms, climatology, and both stages' standardisers and weights.

    Raises:
        ValueError: If the format version, the component kind, a quantile level, or another
            constant is one this package does not implement; if a stage reads a column this
            package cannot build, or a seed has no weights file, or a weights file's first or
            last layer does not match its stage; if the two stages' quantile caps differ; if
            `farms.json` is not in `farm_index` order; if a farm's climatology table lacks a
            (month, half-hour) row or holds a non-finite value; if a key this package reads is
            missing; or if a file this package reads is missing.
    """
    try:
        return _read_bundle(path)
    except KeyError as missing:
        msg = f"bundle at {path} has no key {missing.args[0]!r}"
        raise ValueError(msg) from missing
    except FileNotFoundError as missing:
        msg = f"bundle at {path} has no file {missing.filename or missing}"
        raise ValueError(msg) from missing


def _read_bundle(path: Path) -> SolarBundle:
    manifest = _read_json(path / "manifest.json")
    _check(
        name="bundle_format_version",
        found=manifest["bundle_format_version"],
        expected=BUNDLE_FORMAT_VERSION,
    )
    if len(manifest["components"]) != 1:
        msg = f"expected one component, found {sorted(manifest['components'])}"
        raise ValueError(msg)
    (component_name, component), *_ = manifest["components"].items()
    _check(name="component kind", found=component["kind"], expected=SOLAR_FARM_NN_V1_KIND)
    _check(name="stages", found=sorted(component["stages"]), expected=sorted(STAGE_NAMES))
    config = _read_json(path / manifest["shared_files"]["config"])
    shared, stages = config["shared"], config["components"][component_name]
    _check_shared_constants(shared=shared)
    for stage_name in STAGE_NAMES:
        # The forecast's quantile columns are `DELIVERY_QUANTILES`, so both stages must have been
        # trained at those levels.
        _check(
            name=f"{stage_name}.quantile_levels",
            found=tuple(float(level) for level in stages[stage_name]["quantile_levels"]),
            expected=DELIVERY_QUANTILES,
        )
    weather_config, calibrator_config = stages["weather_to_power"], stages["calibrator"]
    _check(name="calibrator.shift", found=calibrator_config["shift"], expected=False)
    quantile_cap = float(weather_config["quantile_cap"])
    _check(
        name="calibrator.quantile_cap",
        found=float(calibrator_config["quantile_cap"]),
        expected=quantile_cap,
    )
    farms = _farms(entries=_read_json(path / manifest["shared_files"]["farms"])["farms"])
    component_dir = f"components/{component_name}"
    weather_to_power = _stage(
        root=path,
        component_dir=component_dir,
        stage_name="weather_to_power",
        seeds=component["stages"]["weather_to_power"]["seeds"],
        std_floor=float(weather_config["input_std_floor"]),
        quantile_cap=quantile_cap,
        allowed_columns=FEATURE_COLUMNS,
    )
    calibrator = _stage(
        root=path,
        component_dir=component_dir,
        stage_name="calibrator",
        seeds=component["stages"]["calibrator"]["seeds"],
        std_floor=None,
        quantile_cap=quantile_cap,
        allowed_columns=(*QUANTILE_INPUT_COLUMNS, *FEATURE_COLUMNS),
    )
    mixture = MixtureConfig(
        mixture_components=int(weather_config["mixture_components"]),
        log_std_clamp=(
            float(weather_config["log_std_clamp"][0]),
            float(weather_config["log_std_clamp"][1]),
        ),
        bisection_range=float(weather_config["bisection_range"]),
        bisection_steps=int(weather_config["bisection_steps"]),
    )
    for weights in weather_to_power.weights:
        _check_layers(
            stage_name="weather_to_power",
            weights=weights,
            first="net.0",
            last="net.4",
            n_inputs=len(weather_to_power.columns),
            n_outputs=WEATHER_TO_POWER_HEAD_PER_COMPONENT * mixture.mixture_components,
        )
    for weights in calibrator.weights:
        _check_layers(
            stage_name="calibrator",
            weights=weights,
            first="body.0",
            last="head",
            n_inputs=len(calibrator.columns),
            n_outputs=len(DELIVERY_QUANTILES) - 1,
        )
    return SolarBundle(
        model_release=int(manifest["model_release"]),
        research_commit=str(manifest["research_git"]["commit"]),
        refit_month=str(manifest["refit_month"]),
        refit_time_utc=datetime.fromisoformat(manifest["refit_time_utc"]),
        farms=farms,
        weather_to_power=weather_to_power,
        calibrator=calibrator,
        mixture=mixture,
        calibration=CalibratorConfig(
            scale_range_log2=float(calibrator_config["scale_range_log2"]),
            lead_divisor_hours=float(calibrator_config["lead_divisor_hours"]),
            day_of_year_divisor=float(calibrator_config["day_of_year_divisor"]),
        ),
        physics=_physics_config(shared=shared),
        trained_lead_hours=float(shared["lead_hours"]["max_inclusive"]),
        climatology=_climatology(directory=path / component_dir / "climatology", farms=farms),
    )
