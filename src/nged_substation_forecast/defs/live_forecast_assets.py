"""The generic live forecast asset: one Dagster asset per `LiveForecaster` registry entry.

Each asset forecasts 14 days from the freshest usable 00Z ECMWF ENS run and writes one row per
site and half-hour to the `power_forecasts` Delta table. The asset owns what every forecaster
shares: reading the weather and the power, choosing the weather run, running every degradation
check under `guarded`, turning quantiles into delivery rows, and writing. The forecaster package
behind the entry owns its bundle, its inputs, and its neural network, through
`forecaster_common.served.ServedForecaster`. The asset serves hypothesis H1, [a service that
mostly runs
itself](https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/engineering-hypotheses/#h1-a-service-that-mostly-runs-itself):
it writes a forecast every day whatever its weather input does.
"""

from collections.abc import Callable
from datetime import timedelta
from functools import partial

from contracts.settings import Settings
from dagster import AssetExecutionContext, AssetsDefinition, MaterializeResult, asset
from forecaster_common.delivery import delivery_rows
from forecaster_common.served import Checks, Metadata, MetadataValue
from forecaster_common.weather_run import choose_weather_run, weather_checks

from nged_substation_forecast.defs._live_forecast import (
    TRANSIENT_READ_ERRORS,
    guarded,
    partition_nwp_init_time,
    read_cleaned_power,
    read_native_nwp,
    refuse_a_forecast_before_the_refit_time,
    release_metadata,
    report_degradation,
    retry_transient_io,
    stale_bundle_message,
    write_forecast,
)
from nged_substation_forecast.defs._tags import PRODUCTION_LAYER_TAGS
from nged_substation_forecast.defs.assets import ecmwf_ens_partitions
from nged_substation_forecast.defs.forecasters import (
    LIVE_FORECASTERS,
    LiveForecaster,
    bundle_directory,
)


def _report_check(
    *,
    context: AssetExecutionContext,
    settings: Settings,
    entry: LiveForecaster,
    kind: str,
    check: Callable[[], str | None],
) -> None:
    """Run one check, and log and send its message when it finds a degradation."""
    message = check()
    if message is None:
        return
    full_message = f"{entry.asset_name} {message}"
    context.log.warning(full_message)
    report_degradation(entry=entry, kind=kind, message=full_message, settings=settings)


def _run_checks(
    *, context: AssetExecutionContext, settings: Settings, entry: LiveForecaster, checks: Checks
) -> None:
    """Run every check under `guarded`, so a bug in a check cannot stop the forecast."""
    for kind, check in checks.items():
        guarded(
            context=context,
            asset_name=entry.asset_name,
            what=f"run the {kind} check",
            report=partial(
                _report_check,
                context=context,
                settings=settings,
                entry=entry,
                kind=kind,
                check=check,
            ),
        )


def _store(
    values: dict[str, MetadataValue], key: str, compute: Callable[[], MetadataValue]
) -> None:
    values[key] = compute()


def _evaluate_metadata(
    *, context: AssetExecutionContext, entry: LiveForecaster, metadata: Metadata
) -> dict[str, MetadataValue]:
    """Return the metadata with each callable evaluated under `guarded`.

    A callable that raises leaves its key out.
    """
    values: dict[str, MetadataValue] = {}
    for key, value in metadata.items():
        if isinstance(value, str | int | float | bool):
            values[key] = value
        else:
            guarded(
                context=context,
                asset_name=entry.asset_name,
                what=f"compute the {key} metadata",
                report=partial(_store, values, key, value),
            )
    return values


def forecast_partition(
    *, context: AssetExecutionContext, entry: LiveForecaster
) -> MaterializeResult:
    """Forecast the context's partition with the entry's bundle, and write it to `power_forecasts`.

    The steps are the same for every forecaster. The bundle's `prepare` builds the inputs and the
    checks on them, and every check reaches Sentry before the neural network runs, so a forward
    pass that raises on degraded input still leaves an event naming the cause.

    Args:
        context: The asset's context, naming the partition.
        entry: The forecaster to run.

    Returns:
        The run's metadata.
    """
    settings = Settings()
    asset_name = entry.asset_name
    nwp_init_time = partition_nwp_init_time(context.partition_key)
    bundle = entry.load_bundle(bundle_directory(entry=entry, settings=settings))
    refuse_a_forecast_before_the_refit_time(
        asset_name=asset_name, release=bundle.release, partition_key=context.partition_key
    )
    sites = bundle.sites
    needs = bundle.weather
    window = bundle.power_window(nwp_init_time)
    weather = (
        None
        if needs is None
        else retry_transient_io(
            context=context,
            asset_name=asset_name,
            nwp_init_time=nwp_init_time,
            what="read the nwp table",
            retried=TRANSIENT_READ_ERRORS,
            call=lambda: read_native_nwp(
                settings=settings,
                cells=needs.cells,
                columns=needs.columns,
                oldest_init_time=nwp_init_time - timedelta(days=needs.oldest_run_days),
                nwp_init_time=nwp_init_time,
            ),
        )
    )
    cleaned_power = (
        None
        if window is None
        else retry_transient_io(
            context=context,
            asset_name=asset_name,
            nwp_init_time=nwp_init_time,
            what="read the cleaned_power_time_series table",
            retried=TRANSIENT_READ_ERRORS,
            call=lambda: read_cleaned_power(
                settings=settings, time_series_ids=sites["time_series_id"].to_list(), window=window
            ),
        )
    )
    # The reports that need only the bundle and the native rows come before `prepare`, so a
    # `prepare` that raises still leaves their events.
    checks: Checks = {
        "bundle_stale": lambda: stale_bundle_message(
            release=bundle.release, nwp_init_time=nwp_init_time
        )
    }
    weather_init_time = None if weather is None else choose_weather_run(weather)
    if needs is not None and weather is not None:
        checks |= weather_checks(
            native=weather,
            nwp_init_time=nwp_init_time,
            weather_init_time=weather_init_time,
            needs=needs,
        )
    _run_checks(context=context, settings=settings, entry=entry, checks=checks)
    prepared = bundle.prepare(
        nwp_init_time=nwp_init_time,
        weather_init_time=weather_init_time,
        weather=weather,
        cleaned_power=cleaned_power,
    )
    _run_checks(context=context, settings=settings, entry=entry, checks=prepared.checks)
    prepared_metadata = _evaluate_metadata(context=context, entry=entry, metadata=prepared.metadata)
    served = prepared.run()
    _run_checks(context=context, settings=settings, entry=entry, checks=served.checks)
    served_metadata = _evaluate_metadata(context=context, entry=entry, metadata=served.metadata)
    rows = delivery_rows(
        quantiles_mw=served.quantiles_mw,
        sites=sites,
        release=bundle.release,
        model_name=entry.model_name,
        experiment_name=entry.experiment_name,
        weather_init_time=prepared.weather_init_time,
        nwp_init_time=nwp_init_time,
    )
    write_forecast(
        context=context,
        settings=settings,
        asset_name=asset_name,
        experiment_name=entry.experiment_name,
        monitor_slug=entry.monitor_slug,
        rows=rows,
        nwp_init_time=nwp_init_time,
    )
    used = prepared.weather_init_time
    return MaterializeResult(
        metadata={
            "nwp_init_time": "none" if used is None else str(used),
            "power_fcst_init_time": str(rows["power_fcst_init_time"][0]),
            "n_rows": rows.height,
            "n_time_series": rows["time_series_id"].n_unique(),
            **release_metadata(bundle.release),
            **prepared_metadata,
            **served_metadata,
        }
    )


def live_forecast_asset(entry: LiveForecaster) -> AssetsDefinition:
    """Return the Dagster asset that forecasts the entry's sites each day.

    The asset's name, description, and upstream assets come from the entry, so the asset keys,
    stored materialisations, and the rerun sensor's reads are those of a hand-written asset.
    """

    @asset(
        name=entry.asset_name,
        description=entry.description,
        tags=PRODUCTION_LAYER_TAGS,
        partitions_def=ecmwf_ens_partitions,
        deps=list(entry.deps),
    )
    def live_forecast(context: AssetExecutionContext) -> MaterializeResult:
        return forecast_partition(context=context, entry=entry)

    return live_forecast


LIVE_FORECAST_ASSETS: tuple[AssetsDefinition, ...] = tuple(
    live_forecast_asset(entry) for entry in LIVE_FORECASTERS
)
"""One asset per registry entry, which `definitions.py` passes to `Definitions`
explicitly: `load_assets_from_modules` finds only module-level assets, and these are built."""
