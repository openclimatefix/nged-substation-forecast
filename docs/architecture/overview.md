# Architecture Overview

This page and the rest of `architecture/` describe **what is actually built** — the components,
their responsibilities, and the local design rationale recorded next to each. The transferable *why*
— the [design principles](../design-philosophy/design-principles.md) that govern these decisions,
and the [engineering hypotheses](../design-philosophy/engineering-hypotheses.md) they serve — lives
in the [Design Philosophy](../design-philosophy/index.md) section.

The architecture prioritises developer velocity, idempotent re-runs, and strict **training–serving
symmetry** — [one execution path from research to
production](../design-philosophy/design-principles.md#3-one-execution-path-from-research-to-production),
so [nothing gets rewritten on the way to
production](../cross-validation/index.md#nothing-gets-rewritten-on-the-way-to-production). The
primary aim is to develop novel, ambitious, state-of-the-art machine-learning (ML) approaches to
forecasting. We are simultaneously building a "test-harness" production service so that ML research
runs in a production-like environment from day one.

The aim is to manage the *entire* data pipeline in Dagster: download data, validate data, train ML
models, run inference, perform backtests. MLflow tracks every CV run. Re-running a backtest
should be as easy as clicking a button in Dagster. Swapping a new model into production should
require minimal friction.

The system is designed as a modular monorepo using [uv
workspaces](https://docs.astral.sh/uv/concepts/projects/workspaces/), with
[Dagster](https://dagster.io/) orchestrating the data pipeline and [MLflow](https://mlflow.org/)
tracking CV runs. The measured performance engineering behind these choices — storage formats,
lazy evaluation, memory bounds, and Polars' row-index ceiling — lives on [Performance and
Scale](performance.md).

## Core Components

* **Environment & Modularity**: `uv` workspace (Monorepo). Python 3.14. Individual components must
  be pip-installable with expressive type hints.
* **Data Processing**: **Polars**. Chosen for extreme speed and its native `join_asof` functionality
  to guarantee no future-data leakage during feature engineering.
    * **Centralised data preparation**: All data entering ML models passes through a centralised
      preparation step to enforce strict data contracts, handle missing entities, and ensure
      consistency between training and inference.
* **Storage**: **Delta Lake** on cloud object storage for both power data and numerical weather
  prediction (NWP) data. Delta Lake provides ACID transactions, time-travel, and efficient
  partitioning. The same technology is also how forecasts are [delivered to
  NGED](forecast-delivery.md). Each table's physical layout is owned by the `delta_store` package
  (as `contracts` owns its logical shape); the layouts were chosen by measurement rather than
  assumption, and the measured numbers are on [Performance and Scale → Storage
  formats](performance.md#storage-formats-measured-not-assumed).
* **Orchestration**: **Dagster**. Manages the pipeline via Software-Defined Assets (SDAs).
  Partitioned by NWP init time, not substation, allowing models to train globally across all
  substations (if they want to). Dagster is responsible for detecting bad data.
    * **Every asset says whether the live service needs it**, as a `layer` tag valued `production`
      or `research` (`defs/_tags.py`). A tag rather than a `group_name`, Dagster's exclusive,
      primary structural axis — spending it here would foreclose grouping the same assets by
      pipeline stage later, whereas a tag composes with any grouping chosen instead — and not a
      `kind` either, which Dagster reserves (`dagster/kind/*`) for naming the technology an asset
      uses. The seven `production` assets — `power_time_series_and_metadata`,
      `clean_nged_power_data`, `h3_grid_weights`, `ecmwf_ens`,
      `live_primary_substation_forecasts`, `live_solar_forecasts`, and `live_wind_forecasts` — are
      everything the deployment runs. The `research`
      assets are everything else:
      the cross-validation assets, which need an MLflow tracking server the deployment does not
      reach. The tag says whether the service needs an asset, not where the asset runs: the
      `research` assets all run on a researcher's laptop today, and some may move to the cloud
      later, but never onto the VM that runs the live service. Filter either side in the Dagster UI's
      selection box, or on the command line, with `tag:layer=production` / `tag:layer=research`.
* **Configuration Management**: plain YAML for model configs, `pydantic` for validating them, and
  `pydantic-settings` for environment-derived settings. A model YAML in `conf/model/` names its
  `BaseForecaster` subclass as a `_target_` import path, which
  `contracts.config_schemas.import_class` resolves. `register_experiment_job` applies the run's
  `config_overrides` on top and constructs that class's `CONFIG_CLASS`, so pydantic validates every
  hyperparameter at registration time — its name as well as its value. The resolved config is logged
  to MLflow.
* **CV run tracking**: **MLflow**.
* **Visualisation**: Altair for plotting, Marimo for interactive data exploration and web apps.

## The Universal Model Interface

All forecasting models subclass `BaseForecaster` (defined in `ml_core`), which provides a common
`train` / `predict` / `save` / `load` interface. The model wrapper encapsulates the model weights
and all translation logic, keeping Dagster assets completely agnostic to the underlying
implementation. Each subclass of `BaseForecaster` is responsible for defining:

* _Feature engineering_: Each subclass carries a `feature_engineer: ClassVar[FeatureEngineer]`
  strategy (composition, not inheritance) that owns the full preparation pipeline — from raw inputs
  (observed power, gridded NWP, time-series metadata) to an `AllFeatures` frame. The default
  `TabularFeatureEngineer` does the containing-cell NWP spatial join then runs the tabular feature
  pipeline. A future model that needs a different data view (e.g. a CNN wanting a spatial NWP crop
  per time series) overrides `feature_engineer` with a different `FeatureEngineer` subclass without
  touching `BaseForecaster` or any other model. `FeatureEngineer` and `TabularFeatureEngineer` live
  in `packages/ml_core/src/ml_core/features/`.
* _Input translation_: Transforms the canonical `AllFeatures` Polars LazyFrame into the required
  model shape.
* _Output translation_: Converts native model outputs into the strict `PowerForecast` schema.
* _Persistence_: Each subclass owns its own save/load format. `ClimatologyForecaster` writes its
  quantile lookup to `climatology_quantiles.parquet` plus a `meta.json` containing the full
  serialised config. (This may change later. We may switch to saving models using native MLflow
  flavors, which serialize the raw model object directly.)
* _Identity_: `MODEL_NAME` is a class-level constant on each `BaseForecaster` subclass, separate
  from `BaseForecasterConfig`. `experiment_name`, `ml_flow_experiment_id`, and `model_release` (an
  integer, `0` by default, stamped as `power_fcst_model_version`) travel in the config
  instead. All of them are stamped onto every `PowerForecast` row at predict time, so each row is
  self-describing.

## How the live forecasts are served

**One generic asset factory builds every live forecast asset from a registry.** The registry is
`LIVE_FORECASTERS` in `src/nged_substation_forecast/defs/forecasters.py`. The registry holds one
`LiveForecaster` entry per deployment, and each deployment is one bundle, one Dagster asset, and one
Sentry cron monitor. The factory in `defs/live_forecast_assets.py` builds the asset from each entry,
and `defs/schedules.py` builds the entry's job and schedule and, for an entry that reads
`ecmwf_ens`, its rerun sensor. The asset owns the steps the live forecasters share: reading the
weather and the cleaned power for a forecaster that needs them, choosing the weather run, running
the degradation checks, turning quantiles into delivery rows, and writing to `power_forecasts`.
[Forecast the solar farms from the same weather
run](production-deployment.md#forecast-the-solar-farms-from-the-same-weather-run) gives the
deployment decisions behind the shared asset.

**Each forecaster package satisfies one interface, `forecaster_common.served.ServedForecaster`.**
The package owns its bundle, its input columns, and its neural network. The entry's `load_served`
reads the bundle and returns the package's `ServedForecaster`, which the asset drives. Several
entries may share one package, each entry with its own bundle.

**Each entry's bundle is read from `<Settings.bundles_path>/<entry name>`.** The environment
variable `BUNDLES_PATH` sets `Settings.bundles_path`. The production image carries the bundles in
`/app/bundles` and sets `BUNDLES_PATH` to that directory, so the `primary_substation` entry reads
its bundle from `/app/bundles/primary_substation`. [Installing a new monthly
bundle](../live_service/operations.md#installing-a-new-monthly-bundle) gives the steps that put a
new bundle into the image.
