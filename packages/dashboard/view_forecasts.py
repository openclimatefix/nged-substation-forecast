import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")

with app.setup:
    import marimo as mo
    import polars as pl
    from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS, TimeSeriesMetadata
    from contracts.typing_utils import typeddict_to_dict
    from contracts.weather_schemas import Nwp
    from dashboard.data_source import settings_for_source, source_status_message
    from dashboard.forecast_chart import (
        LAG_OPTIONS,
        NWP_ANALYSIS_LEAD,
        NWP_PLOT_VARIABLES,
        PLOT_HISTORY,
        PLOT_HORIZON,
        build_nwp_ensemble_chart,
        build_view_forecast_chart,
    )
    from deltalake import DeltaTable
    from nged_data.storage import scan_cleaned_power
    from weather_utils import select_analysis_proxy, wind_feature_expressions


@app.cell
def _():
    mo.md("""
    # View forecasts

    Pick a time series and a forecast run. The plot shows the forecast median (grey line) inside
    three grey bands, against the observed power (thick blue line), from 24 hours before the
    forecast init time to 14 days after the forecast init time. The init time is when the
    forecast was issued. The darkest band runs from the forecast's 20th to its 80th percentile,
    the middle band from the 5th to the 95th, and the faintest from the 1st to the 99th, so the
    width of the bands is how uncertain the forecast is.

    Optionally compare a second experiment at the same forecast init time, fold, and series.
    Its median and its 5th-to-95th-percentile band appear in orange; the NWP panel continues to
    show the primary experiment.

    Two optional lagged-power lines overlay observed power shifted forward by 7 and by 14
    days. Shifted observed power is the raw material of the models' power-lag features.

    A second panel below shows the numerical weather prediction (NWP) ensemble that fed the
    forecast, on the same time axis, at the H3 cell containing the series. Pick the weather
    variable to plot. H3 is a grid of hexagons covering Great Britain, and the weather is
    averaged over each hexagon. A stitched proxy-analysis line on that second panel stands
    in for the weather that actually happened: we hold no weather observations, so the line
    is assembled from the earliest hours of each successive weather run.
    """)
    return


@app.cell
def _():
    source = mo.ui.radio(
        options=["local", "s3"],
        value="local",
        label="Data source",
        inline=True,
    )
    # Reload is defined here rather than where it is referenced, because marimo never re-runs the
    # cell that *defines* a changed name. This cell also sits above every `mo.stop` below, so the
    # button stays on screen when a missing forecast table has stopped the rest of the app.
    reload = mo.ui.refresh(label="Reload data")
    mo.hstack([source, reload], justify="start", gap=2)
    return reload, source


@app.cell
def _(source):
    settings = settings_for_source(source.value)
    status_message, is_warning = source_status_message(source.value, settings)
    mo.callout(mo.md(status_message), kind="warn") if is_warning else mo.md(status_message)
    return (settings,)


@app.cell
def _(settings):
    metadata_df = TimeSeriesMetadata.validate(
        pl.read_parquet(
            settings.metadata_path, storage_options=typeddict_to_dict(settings.storage_options)
        )
    )
    # Sorting by type first clusters e.g. all the PV sites, or all the primary substations,
    # together, so one kind of series is easy to find in the dropdown.
    series_options = {
        (
            f"{row['time_series_type']} · {row['time_series_name']}"
            f" ({row['units']}) — id {row['time_series_id']}"
        ): row["time_series_id"]
        for row in metadata_df.sort("time_series_type", "time_series_name").iter_rows(named=True)
    }
    # Default to time_series_id 24 rather than the alphabetically-first option. Id 20 (a battery
    # energy storage system, or BESS) sorts first, but holds mostly garbage data. Opening on
    # garbage data makes a poor first impression.
    _default_label = next(
        (label for label, id_ in series_options.items() if id_ == 24), next(iter(series_options))
    )
    series_picker = mo.ui.dropdown(
        options=series_options,
        value=_default_label,
        label="Time series",
        searchable=True,
    )
    return metadata_df, series_picker


@app.cell
def _(reload, settings):
    # Load-bearing, not dead code: every Delta read in the notebook descends from this cell.
    # Referencing `reload` here is what makes the button re-read every one of those Delta reads.
    # The metadata cell above is left out on purpose, because re-running that cell would reset the
    # time-series dropdown to its default.
    reload
    # Delta partition metadata (no data scan) lists the available (experiment_name, fold_id)
    # pairs. If the table is missing entirely (e.g. a fresh local checkout), stop here. The
    # data-source radio above stays usable, so the user can switch to S3.
    try:
        forecast_partitions = DeltaTable(
            settings.power_forecasts_data_path,
            storage_options=typeddict_to_dict(settings.storage_options),
        ).partitions()
    except Exception as error:  # noqa: BLE001 — report any read failure in the callout, never crash.
        forecast_partitions = []
        _load_error = f": `{error}`"
    else:
        _load_error = "."
    mo.stop(
        not forecast_partitions,
        mo.callout(
            mo.md(f"No forecasts found at `{settings.power_forecasts_data_path}`{_load_error}"),
            kind="warn",
        ),
    )
    return (forecast_partitions,)


@app.cell
def _(forecast_partitions):
    fold_ids = sorted({p["fold_id"] for p in forecast_partitions})
    fold_picker = mo.ui.dropdown(
        options=fold_ids,
        value="live" if "live" in fold_ids else fold_ids[0],
        label="Fold",
    )
    return (fold_picker,)


@app.cell
def _(fold_picker, forecast_partitions):
    experiment_names = sorted(
        {p["experiment_name"] for p in forecast_partitions if p["fold_id"] == fold_picker.value}
    )
    # Auto-pick when the fold has a single experiment; the dropdown is only *shown* (in the
    # controls cell below) when there is a genuine choice to make.
    experiment_picker = mo.ui.dropdown(
        options=experiment_names,
        value=experiment_names[-1],
        label="Experiment",
    )
    return experiment_names, experiment_picker


@app.cell
def _(experiment_names, experiment_picker):
    comparison_picker = mo.ui.dropdown(
        options={
            "No comparison": None,
            **{
                f"Experiment: {name}": name
                for name in experiment_names
                if name != experiment_picker.value
            },
        },
        value="No comparison",
        label="Compare with",
    )
    return (comparison_picker,)


@app.cell
def _(experiment_picker, fold_picker, settings):
    available_init_times = (
        pl.scan_delta(
            settings.power_forecasts_data_path,
            storage_options=typeddict_to_dict(settings.storage_options),
        )
        .filter(
            pl.col("experiment_name") == experiment_picker.value,
            pl.col("fold_id") == fold_picker.value,
        )
        .select("power_fcst_init_time")
        .unique()
        .collect()
        .get_column("power_fcst_init_time")
        .sort()
        .to_list()
    )
    return (available_init_times,)


@app.cell
def _(available_init_times):
    available_dates = sorted({t.date() for t in available_init_times})
    date_picker = mo.ui.date(
        start=available_dates[0],
        stop=available_dates[-1],
        value=available_dates[-1],
        label="Forecast date (UTC)",
    )
    return available_dates, date_picker


@app.cell
def _(available_dates, available_init_times, date_picker):
    runs_on_date = [t for t in available_init_times if t.date() == date_picker.value]
    if runs_on_date:
        run_picker = mo.ui.radio(
            options={t.strftime("%H:%M UTC"): t for t in runs_on_date},
            value=runs_on_date[-1].strftime("%H:%M UTC"),
            label="Forecast run",
            inline=True,
        )
        no_runs_message = None
    else:
        _nearest = min(available_dates, key=lambda d: abs(d - date_picker.value))
        run_picker = None
        no_runs_message = mo.callout(
            mo.md(
                f"No forecast runs on {date_picker.value} for this experiment and fold. "
                f"The nearest date with forecasts is **{_nearest}**."
            ),
            kind="warn",
        )
    return no_runs_message, run_picker


@app.cell
def _():
    show_forecast = mo.ui.checkbox(value=True, label="Forecast power")
    show_actuals = mo.ui.checkbox(value=True, label="Actual power")
    # One checkbox per LAG_OPTIONS entry — explicit globals rather than a comprehension,
    # because marimo only makes UI elements reactive when they are bound to top-level names.
    show_lag_7d = mo.ui.checkbox(label="7-day lagged power")
    show_lag_14d = mo.ui.checkbox(label="14-day lagged power")
    weekend_shading = mo.ui.checkbox(value=True, label="Shade weekends")
    nwp_variable_picker = mo.ui.dropdown(
        options={v.label: name for name, v in NWP_PLOT_VARIABLES.items()},
        value=NWP_PLOT_VARIABLES["temperature_2m"].label,
        label="NWP variable",
        searchable=True,
    )
    show_nwp_analysis = mo.ui.checkbox(value=True, label="NWP proxy analysis")
    return (
        nwp_variable_picker,
        show_actuals,
        show_forecast,
        show_lag_14d,
        show_lag_7d,
        show_nwp_analysis,
        weekend_shading,
    )


@app.cell
def _(
    comparison_picker,
    date_picker,
    experiment_names,
    experiment_picker,
    fold_picker,
    no_runs_message,
    run_picker,
    series_picker,
    show_actuals,
    show_forecast,
    show_lag_14d,
    show_lag_7d,
    weekend_shading,
):
    # The run selectors (which forecast to look at) stack vertically as one visual unit. The
    # display toggles (how to draw that forecast) sit beside the run selectors. The NWP controls
    # live with the NWP panel itself (see the NWP chart cell), not here.
    _run_selectors = [series_picker, fold_picker]
    if len(experiment_names) > 1:
        _run_selectors.extend([experiment_picker, comparison_picker])
    _run_selectors.append(date_picker)
    if run_picker is not None:
        _run_selectors.append(run_picker)
    _lines = mo.vstack(
        [mo.md("**Lines**"), show_forecast, show_actuals, show_lag_7d, show_lag_14d],
        gap=0,
    )
    _pickers = [
        mo.vstack(_run_selectors, gap=0.5),
        _lines,
        weekend_shading,
    ]
    _rows = [mo.hstack(_pickers, justify="start", gap=2, wrap=True)]
    if no_runs_message is not None:
        _rows.append(no_runs_message)
    mo.vstack(_rows)
    return


@app.cell
def _(experiment_picker, fold_picker, run_picker, series_picker, settings):
    mo.stop(run_picker is None or run_picker.value is None, mo.md(""))
    init_time = run_picker.value
    _storage = typeddict_to_dict(settings.storage_options)

    forecasts = (
        pl.scan_delta(settings.power_forecasts_data_path, storage_options=_storage)
        .filter(
            pl.col("experiment_name") == experiment_picker.value,
            pl.col("fold_id") == fold_picker.value,
            pl.col("time_series_id") == series_picker.value,
            pl.col("power_fcst_init_time") == init_time,
            pl.col("valid_time") <= init_time + PLOT_HORIZON,
        )
        # nwp_init_time identifies the NWP run for the panel below the power chart. The power
        # chart cell drops the column again, so nwp_init_time is not serialised into the chart
        # data.
        .select("valid_time", *POWER_FCST_QUANTILE_COLUMNS, "nwp_init_time")
        .collect()
    )
    # History starts max(LAG_OPTIONS.values()) — 14 days — before the plotted window. The
    # lagged-power lines are therefore loaded whatever the lag picker says. Toggling a lag re-runs
    # only the chart cell, never this Delta query. The extra rows are trivial: one series and 14
    # more days.
    actuals = (
        scan_cleaned_power(settings.cleaned_power_time_series_data_path, settings.storage_options)
        .filter(
            pl.col("time_series_id") == series_picker.value,
            pl.col("time").is_between(
                init_time - PLOT_HISTORY - max(LAG_OPTIONS.values()),
                init_time + PLOT_HORIZON,
            ),
        )
        .select("time", "power")
        .collect()
    )
    mo.stop(
        forecasts.height == 0,
        mo.callout(
            mo.md("No forecast rows found for this selection — try another run or series."),
            kind="warn",
        ),
    )
    return actuals, forecasts, init_time


@app.cell
def _(comparison_picker, fold_picker, init_time, series_picker, settings):
    comparison_forecasts = None
    comparison_message = None
    if comparison_picker.value is not None:
        comparison_forecasts = (
            pl.scan_delta(
                settings.power_forecasts_data_path,
                storage_options=typeddict_to_dict(settings.storage_options),
            )
            .filter(
                pl.col("experiment_name") == comparison_picker.value,
                pl.col("fold_id") == fold_picker.value,
                pl.col("time_series_id") == series_picker.value,
                pl.col("power_fcst_init_time") == init_time,
                pl.col("valid_time") <= init_time + PLOT_HORIZON,
            )
            .select("valid_time", *POWER_FCST_QUANTILE_COLUMNS)
            .collect()
        )
        if comparison_forecasts.is_empty():
            comparison_message = mo.callout(
                mo.md(
                    f"No forecasts for **{comparison_picker.value}** at this init time, "
                    "fold, and series. Only the primary experiment is plotted."
                ),
                kind="warn",
            )
            comparison_forecasts = None
    return comparison_forecasts, comparison_message


@app.cell
def _(
    actuals,
    comparison_forecasts,
    comparison_message,
    comparison_picker,
    experiment_picker,
    fold_picker,
    forecasts,
    init_time,
    metadata_df,
    series_picker,
    show_actuals,
    show_forecast,
    show_lag_14d,
    show_lag_7d,
    weekend_shading,
):
    _meta = metadata_df.filter(pl.col("time_series_id") == series_picker.value)
    chart = build_view_forecast_chart(
        forecasts.lazy().drop("nwp_init_time"),
        actuals.lazy(),
        power_fcst_init_time=init_time,
        units=_meta["units"].item(),
        title=(
            f"{_meta['time_series_name'].item()} — {_meta['time_series_type'].item()}"
            f" — id {series_picker.value}"
        ),
        subtitle=(
            f"Power forecast init {init_time:%a %d %b %Y %H:%M} UTC"
            f" · experiment {experiment_picker.value} · fold {fold_picker.value}"
        ),
        comparison_forecasts=(
            comparison_forecasts.lazy() if comparison_forecasts is not None else None
        ),
        comparison_label=f"Comparison: {comparison_picker.value}",
        shade_weekends=weekend_shading.value,
        show_forecast=show_forecast.value,
        show_actuals=show_actuals.value,
        lags=[
            lag
            for box, lag in (
                (show_lag_7d, LAG_OPTIONS["7-day lagged power"]),
                (show_lag_14d, LAG_OPTIONS["14-day lagged power"]),
            )
            if box.value
        ],
    )
    # mo.ui.altair_chart serves the data rows as a virtual file instead of inlining the rows in
    # the cell output. Inlining the rows would blow marimo's max-output-size guard. Selections
    # are disabled — the chart's own scale-bound zoom/pan is the intended interaction.
    _chart = mo.ui.altair_chart(chart, chart_selection=False, legend_selection=False)
    mo.vstack([comparison_message, _chart]) if comparison_message is not None else _chart
    return


@app.cell
def _(forecasts, init_time, metadata_df, series_picker, settings):
    _nwp_init_times = forecasts.get_column("nwp_init_time").drop_nulls().unique()
    mo.stop(
        _nwp_init_times.is_empty(),
        mo.callout(
            mo.md(
                "This forecast records no `nwp_init_time` (e.g. a model that uses no weather "
                "data, or a forecast made from average weather because no usable NWP run "
                "existed), so there is no NWP ensemble to plot."
            ),
            kind="info",
        ),
    )
    # A forecast normally comes from a single NWP run. max() picks the freshest if a future
    # experiment ever grows the ensemble with lagged NWP runs — that is, blends the latest weather
    # run with earlier runs to widen the spread of members, which would put more than one run
    # behind one forecast.
    nwp_init_time = _nwp_init_times.max()

    # One run at one H3 cell is 51 members × 85 forecast steps ≈ 4k rows, because `Nwp` carries one
    # *column* per weather variable rather than one row. Every variable for the run is therefore
    # loaded at once. Switching the NWP-variable dropdown then re-runs only the chart cell, never
    # this Delta query. init_time is a partition column, so the filter prunes to one partition.
    # h3_index selects the resolution-5 cell containing this series.
    _series_h3 = metadata_df.filter(pl.col("time_series_id") == series_picker.value)[
        "h3_res_5"
    ].item()
    try:
        nwp = (
            Nwp.scan_delta(settings.nwp_data_path, storage_options=settings.storage_options)
            .filter(
                pl.col("init_time") == nwp_init_time,
                pl.col("h3_index") == _series_h3,
            )
            .with_columns(
                *wind_feature_expressions(height="10m"),
                *wind_feature_expressions(height="100m"),
            )
            .drop("nwp_model_id", "init_time", "h3_index")
            .collect()
        )
        # The proxy-analysis line stitches the first NWP_ANALYSIS_LEAD (27 hours) of every run
        # overlapping the plotted window. It uses the control member only, which NWP_ANALYSIS_LEAD's
        # docstring names. select_analysis_proxy applies the member filter, the max_lead stitch, and
        # the freshest-run-per-valid_time reduction. The cheap partition and row-group filters
        # (init_time range, h3_index) stay on the scan handed to that call, so Delta partition
        # pruning survives. Loading the line here, unconditionally, keeps the "NWP proxy analysis"
        # checkbox instant. The box starts ticked, and clearing or re-ticking the box re-runs only
        # the chart cell, never this Delta query. That Delta query takes ~0.2 s across the ~17
        # pruned init_time partitions. A run older than window_start − NWP_ANALYSIS_LEAD cannot
        # reach the window, so the init_time filter starts there.
        nwp_analysis = (
            select_analysis_proxy(
                Nwp.scan_delta(settings.nwp_data_path, storage_options=settings.storage_options)
                .filter(
                    pl.col("init_time").is_between(
                        init_time - PLOT_HISTORY - NWP_ANALYSIS_LEAD, init_time + PLOT_HORIZON
                    ),
                    pl.col("h3_index") == _series_h3,
                )
                .with_columns(
                    *wind_feature_expressions(height="10m"),
                    *wind_feature_expressions(height="100m"),
                ),
                group_key="h3_index",
                max_lead=NWP_ANALYSIS_LEAD,
            )
            .drop("nwp_model_id", "h3_index")
            .collect()
        )
    except Exception as error:  # noqa: BLE001 — report any read failure in the callout, never crash.
        nwp = pl.DataFrame()
        nwp_analysis = pl.DataFrame()
        _load_error = f": `{error}`"
    else:
        _load_error = "."
    mo.stop(
        nwp.height == 0,
        mo.callout(
            mo.md(
                f"No NWP rows found at `{settings.nwp_data_path}` for this series' H3 cell, for "
                f"the run initialised at {nwp_init_time:%Y-%m-%d %H:%M} UTC{_load_error}"
            ),
            kind="warn",
        ),
    )
    return nwp, nwp_analysis, nwp_init_time


@app.cell
def _(
    init_time,
    nwp,
    nwp_analysis,
    nwp_init_time,
    nwp_variable_picker,
    show_nwp_analysis,
    weekend_shading,
):
    nwp_chart = build_nwp_ensemble_chart(
        nwp.lazy(),
        variable=nwp_variable_picker.value,
        power_fcst_init_time=init_time,
        nwp_init_time=nwp_init_time,
        analysis=nwp_analysis.lazy() if show_nwp_analysis.value else None,
        shade_weekends=weekend_shading.value,
    )
    # The NWP controls sit directly above the panel they affect. When the upstream cells stop
    # because there is no NWP to plot, the controls rightly disappear with the panel.
    mo.vstack(
        [
            mo.hstack([nwp_variable_picker, show_nwp_analysis], justify="start", gap=2),
            mo.ui.altair_chart(nwp_chart, chart_selection=False, legend_selection=False),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
