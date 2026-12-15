"""Load a bundle of Primary substation neural net v1: weights, standardisers, and constants.

The research code in the `nged-ml-research` git repo exports one bundle per monthly refit. The
bundle is a plain directory, described by its own `README.md`: `manifest.json` (format version,
release number, seeds, file list), `config.json` (every constant of the recipe), `primaries.json`
(the 16 Primaries), and one component folder holding the column order, the standardisers, the offset
knots, and each seed's weights as `seed<N>.npz`. `load_bundle` reads every file of the bundle once
and returns a frozen `PrimarySubstationBundle`, so nothing downstream reads a file.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import patito as pt
import polars as pl
import torch
from forecaster_common.bundle import (
    BundleRelease,
    check,
    check_quantile_levels,
    read_bundle_header,
    read_json,
)
from forecaster_common.served import PreparedForecast, ServedSites, WeatherNeeds

KIND: Final[str] = "primary_substation_nn_v1"
"""The manifest's component `kind` of the one neural network this package implements."""

NATIVE_ORIGIN_HOUR_UTC: Final[int] = 9
"""The hour at which the neural network treats the 00Z ECMWF ensemble (ENS) run as available.

That time, 09:00 UTC, is the native origin.
"""

PUBLICATION_DELAY: Final[timedelta] = timedelta(hours=NATIVE_ORIGIN_HOUR_UTC)
"""Native origin minus the ENS run's initialisation time."""

SUMMARY_HORIZON: Final[timedelta] = timedelta(hours=351)
"""How far after the native origin the ENS summary reaches.

The input rows stop at 339 hours, but the daily minimum and maximum temperature columns cover the
whole local day of the last input row, so the summary reaches 12 hours further.
"""

INPUT_HORIZON: Final[timedelta] = timedelta(hours=339)
"""The last input row's lead after the native origin."""

HALF_HOUR_INDEX_START: Final[datetime] = datetime(2019, 9, 1, tzinfo=UTC)
"""Half-hour 0, 00:00 UTC on 1 September 2019, which the lag half-hour-index columns count from."""

HALF_HOUR_INDEX_STEP: Final[timedelta] = timedelta(minutes=30)

CALENDAR_TIMEZONE: Final[str] = "Europe/London"

LAG_CAP_STEPS: Final[int] = 48
"""Half-hours between the newest lag and the native origin: the day lag is at least 24 hours old."""

WEEK_STEPS: Final[int] = 336
"""Half-hours in a week: the week lag's period, and the length of the window the lags read."""

# nged-ml-research calls the trailing-weather columns "B1".
TRAILING_WEATHER_WINDOW_STEPS: Final[tuple[int, int, int]] = (6, 12, 48)
"""The 3-hour, 6-hour, and 24-hour windows of the trailing means, in half-hours."""

type CamsColumnsSource = Literal["arm drop", "arm replay"]
"""How a bundle's two previous-day CAMS columns were filled in training: `"arm drop"` (both are 0)
or `"arm replay"` (real CAMS values)."""

SERVABLE_CAMS_COLUMNS_SOURCE: Final[CamsColumnsSource] = "arm drop"
"""The `cams_columns_source` of a bundle the live service can serve.

Production fills the two previous-day Copernicus Atmosphere Monitoring Service (CAMS) columns with
zeros, which is how the CAMS-free arm (`drop`) was trained. A bundle trained on real CAMS values
(`arm replay`) would read zeros it never saw in training.
"""

_HOLIDAY_CALENDAR: Final[str] = "holidays.country_holidays('GB', subdiv='ENG')"
"""The calendar the bundle must name: the code implements this one and no other."""


@dataclass(frozen=True)
class LagConfig:
    """The day and week lag rule of `config.json` (`components.primary_substation_nn_v1.lags`)."""

    cap_steps: int
    """Half-hours between the newest lag and the native origin."""
    week_steps: int
    clip_sd: float
    age_scale_hours: float
    missing_age_code_day: float
    missing_age_code_week: float
    std_floor: float


@dataclass(frozen=True)
class TrailingWeatherConfig:
    """The constants of the 14 trailing-weather columns.

    nged-ml-research calls these thermal-lag and solar-gain columns "B1".
    """

    cold_snap_threshold_c: float
    cold_snap_cap_days: float
    lookback_steps: int
    min_clear_sky_w_m2: float
    max_clear_sky_index: float
    cams_columns_source: CamsColumnsSource


@dataclass(frozen=True)
class CalendarConfig:
    """The holiday and lockdown constants of `config.json` (`shared.holidays`)."""

    nearest_holiday_clip_days: int
    christmas_clip_days: int
    covid_first_day: datetime
    covid_last_day: datetime


@dataclass(frozen=True)
class NeuralNetConfig:
    """The layout of the 60 input columns and the read-out constants of the neural network."""

    column_slices: dict[str, tuple[int, int]]
    """Group name (`weather`, `spread`, `datetime`, `lead`, `day_lag`, `week_lag`,
    `trailing_weather`) to the half-open column range of that group."""
    lag_half_hour_index_columns: tuple[int, int]
    knot_position_column: int
    n_trailing_weather: int
    mixture_components: int
    log_std_clamp: tuple[float, float]
    bisection_range: float
    bisection_steps: int
    expected_weather_positions: tuple[int, ...]
    """Positions in the first 37 columns of the 28 columns that an expected-weather row holds."""
    input_clip_sd: float
    lead_scale_hours: float
    first_knot_month: str
    """`YYYY-MM` of knot 0."""
    n_knots: int


@dataclass(frozen=True)
class Standardisers:
    """The fold's standardisers, as research fitted them."""

    x37_mean: np.ndarray
    """Float32 mean of the 37 lag-free columns."""
    x37_std: np.ndarray
    trailing_weather_mean: np.ndarray
    """Float32 mean of the 14 trailing-weather columns."""
    trailing_weather_std: np.ndarray
    lag_mean: tuple[float, float]
    """Float64 mean of the day and the week lag value (fraction of effective capacity)."""
    lag_std: tuple[float, float]
    target_mean: np.ndarray
    """Float64 mean of each Primary's target fraction, by `primary_index`."""
    target_std: np.ndarray


@dataclass(frozen=True)
class PrimarySubstationBundle:
    """Everything the forecast reads from one exported bundle."""

    release: BundleRelease
    primaries: pl.DataFrame
    """One row per Primary in `primary_index` order: `primary_index` (Int64), `time_series_id`
    (Int32), `h3_index` (Int64), `latitude` and `longitude` (Float64), `effective_capacity_mw`
    and `capacity_mw` (Float64), and `unit` (String, `MW` or `MVA`)."""
    column_names: tuple[str, ...]
    """The 60 input columns in the neural network's order."""
    neural_net: NeuralNetConfig
    lags: LagConfig
    trailing_weather: TrailingWeatherConfig
    calendar: CalendarConfig
    standardisers: Standardisers
    seeds: tuple[int, ...]
    weights: tuple[dict[str, torch.Tensor], ...]
    """Each seed's tensors, keyed by their `state_dict` names, in `seeds` order."""

    # `forecaster_common.served.ServedForecaster` is satisfied by the members below. They import
    # `substation_demand_forecaster.serving` inside the method, because that module imports the
    # features, which import this module.

    @property
    def weather(self) -> WeatherNeeds:
        """What the forecast reads from the `nwp` table: the Primaries' cells."""
        from substation_demand_forecaster.serving import weather_needs

        return weather_needs(self)

    @property
    def sites(self) -> pt.DataFrame[ServedSites]:
        """The Primaries in the standard sites frame, with no upper bound on the quantiles."""
        return ServedSites.validate(
            self.primaries.select(
                "time_series_id",
                "capacity_mw",
                "unit",
                max_fraction_of_capacity=pl.lit(None, dtype=pl.Float64),
            )
        )

    def power_window(self, nwp_init_time: datetime) -> tuple[datetime, datetime]:
        """Return the window `(lo, hi]` of cleaned power the lags read, up to the native origin."""
        from substation_demand_forecaster.serving import power_window

        return power_window(nwp_init_time)

    def prepare(
        self,
        *,
        nwp_init_time: datetime,
        weather_init_time: datetime | None,
        weather: pl.DataFrame | None,
        cleaned_power: pl.DataFrame | None,
    ) -> PreparedForecast:
        """Build the 60 input columns of one forecast; see `serving.prepare_forecast`."""
        from substation_demand_forecaster.serving import prepare_forecast

        return prepare_forecast(
            bundle=self,
            nwp_init_time=nwp_init_time,
            weather_init_time=weather_init_time,
            weather=weather,
            cleaned_power=cleaned_power,
        )


def _check_shared_constants(*, shared: dict[str, Any]) -> None:
    """Raise if a shared constant differs from the value the code implements."""
    check(
        name="native_origin_hour_utc",
        found=shared["native_origin_hour_utc"],
        expected=NATIVE_ORIGIN_HOUR_UTC,
    )
    check(
        name="publication_delay_hours",
        found=shared["publication_delay_hours"],
        expected=PUBLICATION_DELAY / timedelta(hours=1),
    )
    check(
        name="max_lead_hours_ens_summaries",
        found=shared["max_lead_hours_ens_summaries"],
        expected=SUMMARY_HORIZON / timedelta(hours=1),
    )
    check(
        name="max_lead_hours_trained_and_stored",
        found=shared["max_lead_hours_trained_and_stored"],
        expected=INPUT_HORIZON / timedelta(hours=1),
    )
    check(
        name="half_hour_index_start_utc",
        found=datetime.fromisoformat(shared["half_hour_index_start_utc"]),
        expected=HALF_HOUR_INDEX_START,
    )
    check(
        name="half_hour_index_step_minutes",
        found=shared["half_hour_index_step_minutes"],
        expected=HALF_HOUR_INDEX_STEP / timedelta(minutes=1),
    )
    check(name="calendar_timezone", found=shared["calendar_timezone"], expected=CALENDAR_TIMEZONE)
    check(
        name="holidays.calendar", found=shared["holidays"]["calendar"], expected=_HOLIDAY_CALENDAR
    )


def _primaries(*, entries: list[dict[str, Any]]) -> pl.DataFrame:
    primaries = pl.DataFrame(
        {
            "primary_index": [entry["primary_index"] for entry in entries],
            "time_series_id": [entry["time_series_id"] for entry in entries],
            "h3_index": [entry["h3_res_5"] for entry in entries],
            "latitude": [entry["latitude"] for entry in entries],
            "longitude": [entry["longitude"] for entry in entries],
            "effective_capacity_mw": [entry["effective_capacity_mw"] for entry in entries],
            "capacity_mw": [entry["capacity_mw"] for entry in entries],
            "unit": [entry["unit"] for entry in entries],
        },
        schema={
            "primary_index": pl.Int64,
            "time_series_id": pl.Int32,
            "h3_index": pl.Int64,
            "latitude": pl.Float64,
            "longitude": pl.Float64,
            "effective_capacity_mw": pl.Float64,
            "capacity_mw": pl.Float64,
            "unit": pl.String,
        },
    )
    if primaries["primary_index"].to_list() != list(range(primaries.height)):
        msg = "primaries.json must list the Primaries in primary_index order from 0"
        raise ValueError(msg)
    return primaries


def _neural_net_config(*, component_config: dict[str, Any], n_knots: int) -> NeuralNetConfig:
    return NeuralNetConfig(
        column_slices={
            name: (int(bounds[0]), int(bounds[1]))
            for name, bounds in component_config["column_slices"].items()
        },
        lag_half_hour_index_columns=(
            int(component_config["lag_half_hour_index_columns"][0]),
            int(component_config["lag_half_hour_index_columns"][1]),
        ),
        knot_position_column=int(component_config["knot_position_column"]),
        n_trailing_weather=int(component_config["n_trailing_weather"]),
        mixture_components=int(component_config["mixture_components"]),
        log_std_clamp=(
            float(component_config["log_std_clamp"][0]),
            float(component_config["log_std_clamp"][1]),
        ),
        bisection_range=float(component_config["bisection_range"]),
        bisection_steps=int(component_config["bisection_steps"]),
        expected_weather_positions=tuple(
            int(p) for p in component_config["expected_weather"]["x37_positions"]
        ),
        input_clip_sd=float(component_config["input_clip_sd"]),
        lead_scale_hours=float(component_config["lead_scale_hours"]),
        first_knot_month=str(component_config["offset_knots"]["first_knot_month"]),
        n_knots=n_knots,
    )


def _lag_config(*, lags: dict[str, Any]) -> LagConfig:
    check(name="lags.cap_steps", found=lags["cap_steps"], expected=LAG_CAP_STEPS)
    check(name="lags.week_steps", found=lags["week_steps"], expected=WEEK_STEPS)
    return LagConfig(
        cap_steps=int(lags["cap_steps"]),
        week_steps=int(lags["week_steps"]),
        clip_sd=float(lags["clip_sd"]),
        age_scale_hours=float(lags["age_scale_hours"]),
        missing_age_code_day=float(lags["missing_age_code"]["day"]),
        missing_age_code_week=float(lags["missing_age_code"]["week"]),
        std_floor=float(lags["std_floor"]),
    )


def _trailing_weather_config(*, trailing_weather: dict[str, Any]) -> TrailingWeatherConfig:
    check(
        name="trailing_weather_constants.trailing_windows_steps",
        found=trailing_weather["trailing_windows_steps"],
        expected=list(TRAILING_WEATHER_WINDOW_STEPS),
    )
    return TrailingWeatherConfig(
        cold_snap_threshold_c=float(trailing_weather["cold_snap_threshold_c"]),
        cold_snap_cap_days=float(trailing_weather["cold_snap_cap_days"]),
        lookback_steps=int(trailing_weather["lookback_steps"]),
        min_clear_sky_w_m2=float(trailing_weather["min_clear_sky_w_m2"]),
        max_clear_sky_index=float(trailing_weather["max_clear_sky_index"]),
        cams_columns_source=_cams_columns_source(trailing_weather["cams_columns_source"]),
    )


def _cams_columns_source(value: object) -> CamsColumnsSource:
    match value:
        case "arm drop":
            return "arm drop"
        case "arm replay":
            return "arm replay"
        case _:
            msg = (
                f"bundle trailing_weather_constants.cams_columns_source is {value!r}; expected"
                " 'arm drop' or 'arm replay'"
            )
            raise ValueError(msg)


def _calendar_config(*, holidays: dict[str, Any]) -> CalendarConfig:
    return CalendarConfig(
        nearest_holiday_clip_days=int(holidays["nearest_holiday_clip_days"]),
        christmas_clip_days=int(holidays["christmas_clip_days"]),
        covid_first_day=datetime.fromisoformat(holidays["covid_first_day"]).replace(tzinfo=UTC),
        covid_last_day=datetime.fromisoformat(holidays["covid_last_day"]).replace(tzinfo=UTC),
    )


def _standardisers(*, stored: dict[str, Any], n_primaries: int) -> Standardisers:
    target = stored["target"]
    if target["primary_index"] != list(range(n_primaries)):
        msg = "standardisers.json must hold the target statistics in primary_index order"
        raise ValueError(msg)
    return Standardisers(
        x37_mean=np.asarray(stored["x37"]["mean"], dtype=np.float32),
        x37_std=np.asarray(stored["x37"]["std"], dtype=np.float32),
        trailing_weather_mean=np.asarray(stored["trailing_weather"]["mean"], dtype=np.float32),
        trailing_weather_std=np.asarray(stored["trailing_weather"]["std"], dtype=np.float32),
        lag_mean=(float(stored["lag"]["day"]["mean"]), float(stored["lag"]["week"]["mean"])),
        lag_std=(float(stored["lag"]["day"]["std"]), float(stored["lag"]["week"]["std"])),
        target_mean=np.asarray(target["mean"], dtype=np.float64),
        target_std=np.asarray(target["std"], dtype=np.float64),
    )


def _load_weights(*, root: Path, files: list[str]) -> tuple[dict[str, torch.Tensor], ...]:
    weights = []
    for relative in files:
        with np.load(root / relative) as arrays:
            weights.append({name: torch.from_numpy(arrays[name]) for name in arrays.files})
    return tuple(weights)


def load_bundle(path: Path) -> PrimarySubstationBundle:
    """Read an exported bundle of the Primary substation neural net v1.

    Args:
        path: The bundle directory, holding `manifest.json`.

    Returns:
        The bundle's constants, standardisers, Primaries, and each seed's weights.

    Raises:
        ValueError: If the format version, the number of components, the component kind, the
            quantile levels, or another constant is one this package does not implement; if the
            manifest lists a different number of seeds than weights files; or if `primaries.json`
            or the target statistics in `standardisers.json` are not in `primary_index` order; or
            if a key this package reads is missing, as in a bundle exported with older key names.
    """
    try:
        return _read_bundle(path)
    except KeyError as missing:
        msg = (
            f"bundle at {path} has no key {missing.args[0]!r}; this package reads the bundle key"
            " names with `half_hour_index` and `trailing_weather`, which nged-ml-research"
            " experiment 741 introduced"
        )
        raise ValueError(msg) from missing


def _read_bundle(path: Path) -> PrimarySubstationBundle:
    header = read_bundle_header(path=path, kind=KIND)
    component_name, component, config = header.component_name, header.component, header.config
    shared, component_config = config["shared"], config["components"][component_name]
    _check_shared_constants(shared=shared)
    files = component["files"]
    columns = read_json(path / files["columns"])
    knots = read_json(path / files["offset_knots"])
    primaries = _primaries(entries=read_json(path / header.shared_files["primaries"])["primaries"])
    # The forecast's quantile columns are `DELIVERY_QUANTILES`, so the neural network must have
    # been trained to read those levels out.
    check_quantile_levels(levels=component_config["quantile_levels"], name="quantile_levels")
    if len(component["seeds"]) != len(files["weights"]):
        msg = (
            f"bundle lists {len(component['seeds'])} seed(s) and {len(files['weights'])} weights"
            " file(s); each seed needs one weights file"
        )
        raise ValueError(msg)
    return PrimarySubstationBundle(
        release=header.release,
        primaries=primaries,
        column_names=tuple(column["name"] for column in columns),
        neural_net=_neural_net_config(
            component_config=component_config, n_knots=int(knots["n_knots"])
        ),
        lags=_lag_config(lags=component_config["lags"]),
        trailing_weather=_trailing_weather_config(
            trailing_weather=component_config["trailing_weather_constants"]
        ),
        calendar=_calendar_config(holidays=shared["holidays"]),
        standardisers=_standardisers(
            stored=read_json(path / files["standardisers"]), n_primaries=primaries.height
        ),
        seeds=tuple(int(seed) for seed in component["seeds"]),
        weights=_load_weights(root=path, files=files["weights"]),
    )


def load_servable_bundle(path: Path) -> PrimarySubstationBundle:
    """Read an exported bundle, and raise unless the live service can serve it.

    Args:
        path: The bundle directory, holding `manifest.json`.

    Returns:
        What `load_bundle` returns, for a bundle `require_servable_bundle` accepts.

    Raises:
        ValueError: For the reasons `load_bundle` and `require_servable_bundle` raise it.
    """
    bundle = load_bundle(path)
    require_servable_bundle(bundle)
    return bundle


def require_servable_bundle(bundle: PrimarySubstationBundle) -> None:
    """Raise unless the live service computes every input column the way `bundle` was trained.

    `load_bundle` accepts a bundle trained on real CAMS values, because the golden tests replay its
    fixtures with those values fed in. The live service has no CAMS feed and fills both CAMS
    columns with zeros, so it serves only a bundle whose `cams_columns_source` is
    `SERVABLE_CAMS_COLUMNS_SOURCE`.

    Args:
        bundle: A bundle `load_bundle` returned.

    Raises:
        ValueError: If the bundle's CAMS columns came from a source the live service cannot
            reproduce.
    """
    check(
        name="trailing_weather_constants.cams_columns_source",
        found=bundle.trailing_weather.cams_columns_source,
        expected=SERVABLE_CAMS_COLUMNS_SOURCE,
    )
