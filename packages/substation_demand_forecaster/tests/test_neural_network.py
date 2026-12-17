"""Unit tests of the bundle loader, the ENS summary, and the neural network's forecast."""

import dataclasses
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from _primary_substation_nn_v1_bundle_test_data import write_bundle
from contracts.weather_schemas import ECMWF_ENS_LEAD_TIME_HOURS
from forecaster_common.mixture_quantiles import mixture_quantiles
from substation_demand_forecaster.bundle import (
    PUBLICATION_DELAY,
    SUMMARY_HORIZON,
    PrimarySubstationBundle,
    load_bundle,
    require_servable_bundle,
)
from substation_demand_forecaster.ens_summary import SOURCE_COLUMNS, SUMMARY_COLUMNS, summarise_runs
from substation_demand_forecaster.features import PRIMARY_SUBSTATION_NN_V1_COLUMNS, ExpectedRows
from substation_demand_forecaster.neural_network import forecast, forward

_LEVELS = (0.01, 0.1, 0.5, 0.9, 0.99)
_NO_EXPECTED_ROWS = ExpectedRows(
    primary_index=np.zeros(0, dtype=np.int64),
    half_hour_index=np.zeros(0, dtype=np.int64),
    run_init_time=np.zeros(0, dtype="datetime64[us]"),
    raw=np.zeros((0, 28), dtype=np.float32),
    standardised=np.zeros((0, 28), dtype=np.float16),
)


def test_forecast_scales_each_seed_by_its_primary_and_averages_the_seeds(
    bundle: PrimarySubstationBundle,
) -> None:
    rows = 50
    rng = np.random.default_rng(2)
    matrix = rng.standard_normal((rows, len(PRIMARY_SUBSTATION_NN_V1_COLUMNS))).astype(np.float32)
    primary = np.arange(rows, dtype=np.int64) % 2
    matrix[:, 43:45] = -1  # both lags missing, so both read the zero expected-weather row
    matrix[:, 45] = rng.uniform(-1.0, 5.0, rows)  # knot position, beyond both ends of the knots
    no_rows = ExpectedRows(
        primary_index=np.zeros(0, dtype=np.int64),
        half_hour_index=np.zeros(0, dtype=np.int64),
        run_init_time=np.zeros(0, dtype="datetime64[us]"),
        raw=np.zeros((0, 28), dtype=np.float32),
        standardised=np.zeros((0, 28), dtype=np.float16),
    )
    out = forecast(
        bundle=bundle, matrix=matrix, primary_index=primary, expected_rows=no_rows, levels=_LEVELS
    )
    zeros = torch.zeros((rows, 28), dtype=torch.float16)
    mean = bundle.standardisers.target_mean[primary][:, None]
    std = bundle.standardisers.target_std[primary][:, None]
    for seed, weights in enumerate(bundle.weights):
        raw = forward(
            w=weights, x=torch.from_numpy(matrix), primary=torch.from_numpy(primary),
            expected=(zeros, zeros), config=bundle.neural_net,
        )  # fmt: skip
        config = bundle.neural_net
        standardised = mixture_quantiles(
            raw=raw,
            levels=_LEVELS,
            mixture_components=config.mixture_components,
            log_std_clamp=config.log_std_clamp,
            bisection_range=config.bisection_range,
            bisection_steps=config.bisection_steps,
        ).numpy()
        expected = np.sort(standardised * std + mean, axis=1)
        np.testing.assert_allclose(out.per_seed[seed], expected, rtol=0, atol=1e-6)
    assert not np.allclose(out.per_seed[0], out.per_seed[1])
    np.testing.assert_allclose(out.mean, np.sort(out.per_seed.mean(axis=0), axis=1), atol=1e-7)
    assert (np.diff(out.mean, axis=-1) >= 0).all()


def test_a_nan_forward_pass_leaves_nan_quantiles(bundle: PrimarySubstationBundle) -> None:
    rows = 20
    matrix = np.zeros((rows, len(PRIMARY_SUBSTATION_NN_V1_COLUMNS)), dtype=np.float32)
    matrix[:, 43:45] = -1  # both lags missing, so both read the zero expected-weather row
    primary = np.arange(rows, dtype=np.int64) % 2
    broken = [dict(weights) for weights in bundle.weights]
    broken[0]["embedding.weight"] = broken[0]["embedding.weight"].clone()
    broken[0]["embedding.weight"][0] = torch.nan
    out = forecast(
        bundle=dataclasses.replace(bundle, weights=tuple(broken)), matrix=matrix,
        primary_index=primary, expected_rows=_NO_EXPECTED_ROWS, levels=_LEVELS,
    )  # fmt: skip
    assert np.isnan(out.per_seed[0, primary == 0]).all()
    assert not np.isnan(out.per_seed[0, primary == 1]).any()
    assert not np.isnan(out.per_seed[1]).any()
    assert np.isnan(out.mean[primary == 0]).all()
    assert not np.isnan(out.mean[primary == 1]).any()


def test_forecast_raises_when_a_lag_has_no_expected_row(bundle: PrimarySubstationBundle) -> None:
    matrix = np.zeros((1, len(PRIMARY_SUBSTATION_NN_V1_COLUMNS)), dtype=np.float32)
    matrix[0, 43] = 7
    empty = ExpectedRows(
        primary_index=np.zeros(0, dtype=np.int64),
        half_hour_index=np.zeros(0, dtype=np.int64),
        run_init_time=np.zeros(0, dtype="datetime64[us]"),
        raw=np.zeros((0, 28), dtype=np.float32),
        standardised=np.zeros((0, 28), dtype=np.float16),
    )
    with pytest.raises(ValueError, match="no expected-weather row"):
        forecast(
            bundle=bundle,
            matrix=matrix,
            primary_index=np.zeros(1, dtype=np.int64),
            expected_rows=empty,
            levels=_LEVELS,
        )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            {"components": {"primary_substation_nn_v1": {"kind": "another_kind"}}},
            "component kind",
        ),
    ],
)
def test_load_bundle_rejects_a_bundle_it_cannot_serve(
    tmp_path: Path, overrides: dict, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        load_bundle(write_bundle(tmp_path / "bundle", manifest_overrides=overrides))


@pytest.mark.parametrize(
    ("keys", "value"),
    [
        (("shared", "native_origin_hour_utc"), 6),
        (("shared", "publication_delay_hours"), 6.0),
        (("shared", "max_lead_hours_ens_summaries"), 360.0),
        (("shared", "max_lead_hours_trained_and_stored"), 336.0),
        (("shared", "half_hour_index_start_utc"), "2019-09-01T00:30:00+00:00"),
        (("shared", "half_hour_index_step_minutes"), 60),
        (("shared", "calendar_timezone"), "UTC"),
        (("shared", "holidays", "calendar"), "holidays.country_holidays('GB', subdiv='SCT')"),
        (
            (
                "components",
                "primary_substation_nn_v1",
                "trailing_weather_constants",
                "cams_columns_source",
            ),
            "arm replay",
        ),
        (
            (
                "components",
                "primary_substation_nn_v1",
                "trailing_weather_constants",
                "cams_columns_source",
            ),
            "arm unknown",
        ),
        (("components", "primary_substation_nn_v1", "lags", "cap_steps"), 96),
        (("components", "primary_substation_nn_v1", "lags", "week_steps"), 672),
        (("components", "primary_substation_nn_v1", "quantile_levels"), [0.1, 0.5, 0.9]),
    ],
)
def test_a_changed_config_constant_is_refused(
    tmp_path: Path, keys: tuple[str, ...], value: object
) -> None:
    root = write_bundle(tmp_path / "bundle")
    config = json.loads((root / "config.json").read_text())
    *parents, leaf = keys
    node = config
    for key in parents:
        node = node[key]
    node[leaf] = value
    (root / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match=leaf):
        require_servable_bundle(load_bundle(root))


def test_a_seed_without_a_weights_file_is_refused(tmp_path: Path) -> None:
    root = write_bundle(tmp_path / "bundle")
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["components"]["primary_substation_nn_v1"]["seeds"].append(2)
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="3 seed"):
        load_bundle(root)


@pytest.mark.parametrize(
    "path", ["primaries.json", "components/primary_substation_nn_v1/standardisers.json"]
)
def test_primaries_out_of_primary_index_order_are_refused(tmp_path: Path, path: str) -> None:
    root = write_bundle(tmp_path / "bundle")
    stored = json.loads((root / path).read_text())
    if path == "primaries.json":
        stored["primaries"] = stored["primaries"][::-1]
    else:
        stored["target"]["primary_index"] = stored["target"]["primary_index"][::-1]
    (root / path).write_text(json.dumps(stored))
    with pytest.raises(ValueError, match="primary_index order"):
        load_bundle(root)


def test_ens_summary_has_no_null_input_over_the_full_ens_lead_schedule(
    bundle: PrimarySubstationBundle,
) -> None:
    """Every served half-hour has every summary column, radiation included, on the real schedule.

    The ENS summary upsamples radiation non-strictly, so a native step off
    `ECMWF_ENS_LEAD_TIME_HOURS` is dropped and leaves its window null. This test feeds the full
    schedule, 3-hourly to 144 hours then 6-hourly, and fails if any served row has a null input.
    """
    init = datetime(2026, 6, 21, tzinfo=UTC)
    valid = [init + timedelta(hours=lead) for lead in ECMWF_ENS_LEAD_TIME_HOURS]
    nwp = pl.concat(
        pl.DataFrame(
            {
                "nwp_model_id": "ECMWF_ENS_0_25_degree",
                "init_time": init,
                "valid_time": valid,
                "ensemble_member": member,
                "h3_index": bundle.primaries["h3_index"][0],
                "wind_u_10m": 3.0 + member,
                "wind_v_10m": 4.0,
            }
            | dict.fromkeys(SOURCE_COLUMNS.values(), 100.0 + member)
        )
        for member in (0, 1)
    ).with_columns(
        pl.col("init_time", "valid_time").cast(pl.Datetime("us", "UTC")),
        pl.col("ensemble_member").cast(pl.Int8),
        pl.col(*SOURCE_COLUMNS.values(), "wind_u_10m", "wind_v_10m").cast(pl.Float32),
    )
    summary = summarise_runs(nwp.lazy(), bundle.primaries).collect()
    assert summary.height == SUMMARY_HORIZON / timedelta(minutes=30)
    assert summary["valid_time"].max() == init + PUBLICATION_DELAY + SUMMARY_HORIZON
    nulls = {column: summary[column].null_count() for column in SUMMARY_COLUMNS}
    assert not any(nulls.values()), nulls
    non_finite = {column: (~summary[column].is_finite()).sum() for column in SUMMARY_COLUMNS}
    assert not any(non_finite.values()), non_finite


def test_a_bundle_with_old_key_names_is_refused_with_a_value_error(tmp_path: Path) -> None:
    root = write_bundle(tmp_path / "bundle")
    config_path = root / "config.json"
    config = json.loads(config_path.read_text())
    config["shared"]["grid_start_utc"] = config["shared"].pop("half_hour_index_start_utc")
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="half_hour_index_start_utc"):
        load_bundle(root)


def test_ens_summary_takes_wind_speed_per_member_before_averaging(
    bundle: PrimarySubstationBundle,
) -> None:
    init = datetime(2026, 4, 17, tzinfo=UTC)
    valid = [init + timedelta(hours=h) for h in range(25)]
    frames = []
    for member, sign, temperature in [(0, 1.0, 1.0), (1, -1.0, 3.0)]:
        frames.append(
            pl.DataFrame(
                {
                    "nwp_model_id": "ECMWF_ENS_0_25_degree",
                    "init_time": init,
                    "valid_time": valid,
                    "ensemble_member": member,
                    "h3_index": bundle.primaries["h3_index"][0],
                    "wind_u_10m": 3.0 * sign,
                    "wind_v_10m": 4.0 * sign,
                }
                | dict.fromkeys(SOURCE_COLUMNS.values(), 0.0)
                | {"temperature_2m": temperature}
            )
        )
    nwp = pl.concat(frames).with_columns(
        pl.col("init_time", "valid_time").cast(pl.Datetime("us", "UTC")),
        pl.col("ensemble_member").cast(pl.Int8),
        pl.col(*SOURCE_COLUMNS.values(), "wind_u_10m", "wind_v_10m").cast(pl.Float32),
    )
    summary = summarise_runs(nwp.lazy(), bundle.primaries).collect()
    # The 15 hours from O + 30 minutes to init + 24 hours.
    assert summary.height == 30
    assert summary["time_series_id"].unique().to_list() == [101]
    assert summary["valid_time"].min() == init + timedelta(hours=9, minutes=30)
    np.testing.assert_allclose(summary["mean_wind_speed_10m"].to_numpy(), 5.0, rtol=1e-6)
    np.testing.assert_allclose(summary["std_wind_speed_10m"].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(summary["mean_temperature_2m"].to_numpy(), 2.0, rtol=1e-6)
    # The population standard deviation of 1 and 3.
    np.testing.assert_allclose(summary["std_temperature_2m"].to_numpy(), 1.0, rtol=1e-6)
