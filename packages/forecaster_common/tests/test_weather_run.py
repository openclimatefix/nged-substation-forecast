"""Tests of the weather-run choice and the checks on the run a forecast used."""

from datetime import UTC, datetime, timedelta
from typing import Final

import polars as pl
import pytest
from contracts.weather_schemas import ECMWF_ENS_ENSEMBLE_MEMBERS, ECMWF_ENS_LEAD_TIME_HOURS
from forecaster_common.served import WeatherNeeds
from forecaster_common.weather_run import (
    choose_weather_run,
    describe_run_faults,
    weather_checks,
)

_DAY: Final[datetime] = datetime(2026, 4, 17, tzinfo=UTC)
_CELLS: Final[tuple[int, int]] = (1001, 1002)
_RADIATION: Final[str] = "downward_short_wave_radiation_flux_surface"
_COLUMNS: Final[tuple[str, ...]] = ("temperature_2m", _RADIATION)
_NEEDS: Final[WeatherNeeds] = WeatherNeeds(
    columns=_COLUMNS, cells=frozenset(_CELLS), oldest_run_days=13, fallback="the fallback"
)


def _run(init_time: datetime, *, cells: tuple[int, ...] = _CELLS) -> pl.DataFrame:
    """Return a whole run: every member, every lead, with a finite value in every column."""
    return (
        pl.DataFrame(
            {
                "h3_index": [cell for cell in cells for _ in ECMWF_ENS_ENSEMBLE_MEMBERS],
                "ensemble_member": list(ECMWF_ENS_ENSEMBLE_MEMBERS) * len(cells),
            }
        )
        .join(
            pl.DataFrame({"lead": ECMWF_ENS_LEAD_TIME_HOURS}),
            how="cross",
        )
        .select(
            "h3_index",
            "ensemble_member",
            init_time=pl.lit(init_time, dtype=pl.Datetime("us", "UTC")),
            valid_time=(
                pl.lit(init_time, dtype=pl.Datetime("us", "UTC")) + pl.duration(hours="lead")
            ),
            temperature_2m=pl.lit(10.0),
            **{_RADIATION: pl.lit(100.0)},
        )
    )


def _faults(native: pl.DataFrame) -> list[str]:
    return describe_run_faults(
        native=native, init_time=_DAY, cells=_CELLS, weather_columns=_COLUMNS
    )


def test_a_whole_run_has_no_faults() -> None:
    assert _faults(_run(_DAY)) == []


def test_describe_run_faults_names_each_shortfall() -> None:
    lead_6 = _DAY + timedelta(hours=6)
    faulty = (
        _run(_DAY)
        .filter(
            pl.col("h3_index") == _CELLS[0],
            pl.col("valid_time") != lead_6,
            pl.col("valid_time") <= _DAY + timedelta(hours=300),
            pl.col("ensemble_member") != max(ECMWF_ENS_ENSEMBLE_MEMBERS),
        )
        .with_columns(
            pl.when(pl.col("ensemble_member") == 3)
            .then(None)
            .otherwise(pl.col(_RADIATION))
            .alias(_RADIATION)
        )
    )
    faults = _faults(faulty)
    assert len(faults) == 5
    assert faults[0] == f"no rows in H3 cell(s) [{_CELLS[1]}]"
    assert "fewer than 51 members at some lead" in faults[1]
    assert faults[2] == f"missing lead time(s) in hours, by H3 cell: {{{_CELLS[0]}: [6]}}"
    assert faults[3] == f"the run stops short of 360 h, by H3 cell: {{{_CELLS[0]}: 300}}"
    assert f"null or non-finite {_RADIATION}" in faults[4]


def test_a_lead_missing_from_one_cell_only_is_found() -> None:
    lead_6 = _DAY + timedelta(hours=6)
    faulty = _run(_DAY).filter((pl.col("h3_index") != _CELLS[1]) | (pl.col("valid_time") != lead_6))
    assert _faults(faulty) == [f"missing lead time(s) in hours, by H3 cell: {{{_CELLS[1]}: [6]}}"]


def test_a_member_missing_from_the_later_leads_in_every_cell_is_found() -> None:
    lead_144 = _DAY + timedelta(hours=144)
    whole = _run(_DAY)
    faulty = whole.filter((pl.col("ensemble_member") != 7) | (pl.col("valid_time") < lead_144))
    n_late_leads = whole.filter(pl.col("valid_time") >= lead_144)["valid_time"].n_unique()
    assert _faults(faulty) == [
        (
            f"fewer than 51 members at some lead in H3 cell(s) {sorted(_CELLS)} (fewest 50, at up"
            f" to {n_late_leads} lead(s) in a cell)"
        )
    ]


def test_a_null_value_at_one_lead_is_counted() -> None:
    lead_6 = _DAY + timedelta(hours=6)
    whole = _run(_DAY)
    faulty = whole.with_columns(
        temperature_2m=pl.when(pl.col("valid_time") == lead_6)
        .then(None)
        .otherwise(pl.col("temperature_2m"))
    )
    n_null = whole.filter(pl.col("valid_time") == lead_6).height
    assert _faults(faulty) == [f"{n_null} null or non-finite temperature_2m value(s)"]


def test_a_nan_and_an_infinite_value_are_counted() -> None:
    lead_6 = _DAY + timedelta(hours=6)
    whole = _run(_DAY)
    at_lead_6 = pl.col("valid_time") == lead_6
    faulty = whole.with_columns(
        temperature_2m=pl.when(at_lead_6).then(float("nan")).otherwise(pl.col("temperature_2m")),
        **{_RADIATION: pl.when(at_lead_6).then(float("inf")).otherwise(pl.col(_RADIATION))},
    )
    n_rows = whole.filter(at_lead_6).height
    assert _faults(faulty) == [
        f"{n_rows} null or non-finite temperature_2m value(s)",
        f"{n_rows} null or non-finite {_RADIATION} value(s) after lead 0",
    ]


def test_a_deaccumulated_column_is_judged_after_lead_0_only() -> None:
    lead_0 = pl.col("valid_time") == pl.col("init_time")
    faulty = _run(_DAY).with_columns(
        pl.when(lead_0).then(None).otherwise(pl.col(_RADIATION)).alias(_RADIATION)
    )
    assert _faults(faulty) == []


@pytest.mark.parametrize(("last_lead_hours", "usable"), [(9, False), (12, True)])
def test_a_run_is_usable_only_with_a_row_after_its_09_utc_native_origin(
    last_lead_hours: int, usable: bool
) -> None:
    older = _DAY - timedelta(days=1)
    short_day_run = _run(_DAY).filter(
        pl.col("valid_time") <= _DAY + timedelta(hours=last_lead_hours)
    )
    native = pl.concat([_run(older), short_day_run])
    assert choose_weather_run(native) == (_DAY if usable else older)


def test_the_freshest_usable_run_is_chosen_and_no_rows_means_no_run() -> None:
    native = pl.concat([_run(_DAY - timedelta(days=days)) for days in (3, 1, 2)])
    assert choose_weather_run(native) == _DAY - timedelta(days=1)
    assert choose_weather_run(native.clear()) is None


def _messages(
    native: pl.DataFrame, weather_init_time: datetime | None, nwp_init_time: datetime = _DAY
) -> dict[str, str | None]:
    checks = weather_checks(
        native=native,
        nwp_init_time=nwp_init_time,
        weather_init_time=weather_init_time,
        needs=_NEEDS,
    )
    return {kind: check() for kind, check in checks.items()}


def test_a_whole_day_run_reports_nothing() -> None:
    assert _messages(_run(_DAY), _DAY) == {"day_run_missing": None, "day_run_incomplete": None}


def test_a_missing_day_run_names_the_run_used_and_the_fallback() -> None:
    older = _DAY - timedelta(days=2)
    messages = _messages(_run(older), older)
    assert messages["day_run_missing"] == (
        "forecast the 2026-04-17 partition from the 2026-04-15 00Z ENS run, 2 missed runs old,"
        " because the day's run has no rows after its 09:00 UTC native origin in the sites' H3"
        " cells. Where that run lacks a weather input, the forecast used the fallback."
    )
    assert messages["day_run_incomplete"] is None


def test_one_missed_run_is_singular() -> None:
    older = _DAY - timedelta(days=1)
    message = _messages(_run(older), older)["day_run_missing"]
    assert message is not None
    assert "1 missed run old," in message


def test_no_usable_run_names_the_runs_read_and_the_fallback() -> None:
    messages = _messages(_run(_DAY).clear(), None)
    assert messages == {
        "day_run_missing": (
            "forecast the 2026-04-17 partition from the fallback alone: no usable run in the runs"
            " read, from 2026-04-04 to 2026-04-17."
        ),
        "day_run_incomplete": None,
    }


def test_an_incomplete_run_is_judged_whatever_its_age() -> None:
    older = _DAY - timedelta(days=3)
    faulty = _run(older).filter(pl.col("h3_index") == _CELLS[0])
    message = _messages(faulty, older)["day_run_incomplete"]
    assert message == (
        f"forecast from an incomplete 2026-04-14 00Z ENS run: no rows in H3 cell(s) [{_CELLS[1]}]."
        " The forecast used what is present: the ensemble mean and spread are those of the"
        " members with a finite value, a lead missing from every member is interpolated from its"
        " neighbours, and where an input is still missing the forecast used the fallback."
    )
