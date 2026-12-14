"""Dagster definitions entry point."""

from contracts.settings import get_settings
from dagster import Definitions, load_assets_from_modules

from nged_substation_forecast._sentry import init_sentry
from nged_substation_forecast.defs import (
    assets,
    checks,
    cleaning_assets,
    cv_assets,
    jobs,
    primary_substation_forecast_assets,
    schedules,
    sign_repair_check,
    solar_forecast_assets,
)

all_assets = load_assets_from_modules(
    [assets, cleaning_assets, cv_assets, primary_substation_forecast_assets, solar_forecast_assets]
)

# Initialise Sentry once per process. This module is imported by every Dagster process — the
# daemon, the webserver, and each run worker — so error telemetry is active wherever code runs.
# A no-op unless a Sentry DSN is configured.
init_sentry(get_settings())

defs = Definitions(
    assets=all_assets,
    asset_checks=[
        checks.power_data_is_fresh,
        checks.cleaned_power_keeps_up_with_raw,
        sign_repair_check.power_sign_repair_matches_expected_readings,
    ],
    jobs=[jobs.register_experiment_job],
    schedules=[
        schedules.power_time_series_and_metadata_schedule,
        schedules.ecmwf_ens_schedule,
        schedules.live_primary_substation_forecasts_schedule,
        schedules.live_solar_forecasts_schedule,
    ],
    sensors=[
        schedules.rerun_live_primary_substation_forecasts_on_the_day_run,
        schedules.rerun_live_solar_forecasts_on_the_day_run,
    ],
)
