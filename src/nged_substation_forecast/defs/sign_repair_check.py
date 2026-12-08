"""The temporary Dagster asset check on series 28's sign repair.

NGED's files hold every reading of series 28 stamped before 08:30 UTC on 25 November 2026 with the
wrong sign. We call 08:30 series 28's sign-change time: it is the ``endTime`` of the first reading
NGED published with the correct sign. ``power_sign_repair_matches_expected_readings`` warns when
series 28's raw stored power around that time differs from a hard-coded table of the correctly
signed readings. The ingest negates the readings stamped before the sign-change time, as the
series 28 entry in ``POWER_SIGN_CORRECTED_BEFORE`` (in ``contracts.power_schemas``) records. The
check covers series 28 only, and only the 8 readings from 06:30 to 10:00 UTC that day.

The check lives in its own module because it is temporary. The check guards one repair to NGED's
old files, so the check has a job only while the ingest still reads files that carry the wrong
sign and NGED might still republish those files with the correct sign. Delete the check once
either of two conditions holds:

- NGED will never republish history for series 28 with the correct sign, so the repair in
  ``POWER_SIGN_CORRECTED_BEFORE`` can never negate a reading a second time; or
- the ingest of NGED's old files is removed, and NGED's new bucket carries the correct sign for
  series 28 before 08:30 UTC on 25 November 2026. If the new bucket still carries the wrong sign,
  the repair has to move to the new reader instead of being deleted.

Removal is tracked in
[issue #1734 (Remove the series 28 sign repair and its check once NGED's history is corrected)](https://github.com/openclimatefix/nged-substation-forecast/issues/1734).

Deleting the check means deleting all of the following:

- this file, ``src/nged_substation_forecast/defs/sign_repair_check.py``;
- ``tests/test_sign_repair_check.py``, and
  ``test_sign_repair_reader_reads_the_raw_power_table_over_s3`` in
  ``tests/test_s3_data_paths.py``;
- the check's registration in ``src/nged_substation_forecast/definitions.py``, and its assertion in
  ``test_definitions_resolve`` in ``tests/test_assets.py``;
- in ``packages/contracts/src/contracts/power_schemas.py``, the series 28 entry in
  ``POWER_SIGN_CORRECTED_BEFORE`` and ``PowerTimeSeries.correct_wrong_signs``, together with the
  call to ``correct_wrong_signs`` in ``packages/nged_data/src/nged_data/read_nged_json.py``, its
  test ``test_series_28_readings_before_the_sign_instant_are_negated`` in
  ``packages/nged_data/tests/test_read_nged_json.py``, and the ``correct_wrong_signs`` tests in
  ``packages/contracts/tests/test_power_time_series.py``;
- the bullet "Repair a known wrong sign at the ingestion boundary" in
  ``packages/contracts/README.md``;
- ``report_check_warning`` in ``src/nged_substation_forecast/_sentry.py`` and its test in
  ``tests/test_sentry.py``, unless another check has started to call ``report_check_warning``;
- the doc paragraphs that name the check:

    - ``docs/live_service/operations.md``: "Reading the sign-repair check", with its two bullets
      and the paragraph after them;
    - ``docs/live_service/sentry.md``: the bullet "The sign-repair warning *is* sent";
    - ``docs/architecture/production-deployment.md``: the bullet "Check warnings" under "Send
      telemetry to Sentry", and the count "the three standalone ``@asset_check``s" in that
      section, which drops to two;
    - ``docs/roadmap/data-cleaning.md``: the whole section "NGED stored one grid supply point
      with the wrong sign, and our ingest repairs it";
    - ``docs/design-philosophy/inherent-stability.md``: the series 28 row of the degradation
      table, and the check's name in rule 7, whose count of standalone checks drops from three to
      two;
    - ``docs/live_service/aws.md``: the check's name in the "Check the asset checks" step;
    - the docstrings that name the check: ``power_time_series_and_metadata`` in
      ``src/nged_substation_forecast/defs/assets.py``, ``clean_nged_power_data`` in
      ``src/nged_substation_forecast/defs/cleaning_assets.py``, the module docstring of
      ``src/nged_substation_forecast/_sentry.py``, and the docstring of
      ``POWER_SIGN_CORRECTED_BEFORE`` in ``packages/contracts/src/contracts/power_schemas.py``.

If ``report_check_warning`` is deleted too, also remove or recount every place that describes it:

- ``src/nged_substation_forecast/_sentry.py``: the ``report_check_warning`` sentence in the module
  docstring, the "six explicit senders" in ``init_sentry``'s docstring (back to five), and the
  "other five senders" in ``FAULT_CATEGORY_TAG``'s docstring (back to four);
- ``docs/architecture/production-deployment.md``, under "Send telemetry to Sentry": the "Stored
  data is wrong" table row, the ``report_check_warning`` half of the sentence on which warning
  events carry an exception, the "six senders" sentence and its ``report_check_warning`` clause,
  and "Four independent Sentry mechanisms" (back to three);
- ``docs/live_service/sentry.md``: the sign-repair warnings in the opening sentence, the
  ``asset_check:*`` warning in the alert-rule step, and the ``warning``-level half of the
  ``asset_check:*`` gloss in the routing step;
- ``docs/live_service/operations.md``: the ``asset_check`` warning in "What a Sentry event's tags
  tell you first".

Like the checks in ``nged_substation_forecast.defs.checks``, the check is
``AssetCheckSeverity.WARN`` and ``blocking=False``, and its whole body sits under a catch-all that
re-raises only cancellation, so nothing the body does can fail the hourly production run. The
module docstring of ``nged_substation_forecast.defs.checks`` gives the reasons.
"""

import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Final

import polars as pl
from contracts.settings import Settings
from contracts.typing_utils import typeddict_to_dict
from contracts.uri import ObjectStoreOptions, delta_table_exists
from dagster import (
    AssetCheckResult,
    AssetCheckSeverity,
    DagsterExecutionInterruptedError,
    asset_check,
)

from nged_substation_forecast._sentry import report_check_degradation, report_check_warning
from nged_substation_forecast.defs.assets import power_time_series_and_metadata

logger = logging.getLogger(__name__)

_SERIES_28_EXPECTED_POWER_MW: Final[Mapping[datetime, float]] = {
    datetime(2026, 11, 25, 6, 30, tzinfo=UTC): 73.191,
    datetime(2026, 11, 25, 7, 0, tzinfo=UTC): 77.437,
    datetime(2026, 11, 25, 7, 30, tzinfo=UTC): 83.715,
    datetime(2026, 11, 25, 8, 0, tzinfo=UTC): 91.483,
    datetime(2026, 11, 25, 8, 30, tzinfo=UTC): 89.436,
    datetime(2026, 11, 25, 9, 0, tzinfo=UTC): 84.788,
    datetime(2026, 11, 25, 9, 30, tzinfo=UTC): 72.371,
    datetime(2026, 11, 25, 10, 0, tzinfo=UTC): 64.205,
}
"""Series 28's correctly signed power, in MW, for the eight readings around its sign-change time.

Keyed by ``time``, the reading's ``endTime`` in NGED's JSON. The sign-change time is 08:30 UTC on
25 November 2026, the ``endTime`` of the first reading NGED stored with the correct sign. The four
readings stamped before 08:30 have the wrong sign in NGED's files, and the ingest negates them, as
``POWER_SIGN_CORRECTED_BEFORE`` records. The values are the stored values after that repair, and
they agree with NGED's report that the sign is correct from the 08:30 reading onwards: the power
keeps its sign across 08:30. A stored reading that is missing, or differs from its value here by
more than ``_SIGN_REPAIR_TOLERANCE_MW``, means the raw table does not hold the repaired readings.
"""

_SIGN_REPAIR_TOLERANCE_MW: Final[float] = 0.01
"""How far, in MW, a stored reading may differ from its expected value and still match.

Stored power is ``Float32``, which rounds these values by about 0.000004 MW, and a wrong sign moves
a reading by at least 128 MW.
"""


def _differing_readings(
    stored: Mapping[datetime, float], expected: Mapping[datetime, float], tolerance: float
) -> list[str]:
    """Describe each expected reading that ``stored`` lacks or holds off by over ``tolerance``.

    Args:
        stored: Stored power, in MW, keyed by ``time``. Times absent from ``expected`` are ignored.
        expected: Expected power, in MW, keyed by ``time``.
        tolerance: The largest absolute difference, in MW, that still counts as a match.

    Returns:
        One phrase per differing reading, in time order, such as
        ``"06:30 stored -73.191 MW, expected +73.191 MW"``. Empty when every reading matches.
    """
    differing = []
    for time, expected_power in sorted(expected.items()):
        stored_power = stored.get(time)
        if stored_power is None:
            differing.append(f"{time:%H:%M} missing, expected {expected_power:+.3f} MW")
        elif abs(stored_power - expected_power) > tolerance:
            differing.append(
                f"{time:%H:%M} stored {stored_power:+.3f} MW, expected {expected_power:+.3f} MW"
            )
    return differing


def _read_series_28_readings(
    raw_path: str, storage_options: ObjectStoreOptions | None
) -> dict[datetime, float]:
    """Read series 28's stored power for the times in ``_SERIES_28_EXPECTED_POWER_MW``.

    The filter is the scan's first operation, so it pushes down to the Delta scan, which skips
    every file and row group whose statistics rule out series 28 in that window, rather than
    reading the whole raw table.

    Args:
        raw_path: The raw ``power_time_series`` Delta table.
        storage_options: Object-store options for ``raw_path``, or ``None`` for a local path.

    Returns:
        The stored ``power`` keyed by ``time``.
    """
    stored = (
        pl.scan_delta(raw_path, storage_options=typeddict_to_dict(storage_options))
        .filter(
            pl.col("time_series_id") == 28,
            pl.col("time").is_between(
                min(_SERIES_28_EXPECTED_POWER_MW), max(_SERIES_28_EXPECTED_POWER_MW)
            ),
        )
        .select("time", "power")
        .collect()
    )
    return dict(zip(stored["time"], stored["power"], strict=True))


def _check_power_sign_repair() -> AssetCheckResult:
    """Compare series 28's stored readings with the expected ones.

    Split out from the check itself so the check's ``except`` wraps the whole body.
    """
    settings = Settings()
    raw_path = settings.power_time_series_data_path
    if not delta_table_exists(raw_path, settings.storage_options):
        return AssetCheckResult(
            passed=True, description=f"Nothing stored yet: {raw_path} does not exist."
        )
    stored = _read_series_28_readings(raw_path=raw_path, storage_options=settings.storage_options)
    if not stored:
        return AssetCheckResult(
            passed=True,
            description="No reading of series 28 in the window: the raw power table holds no"
            " reading of series 28 from 06:30 to 10:00 UTC on 25 November 2026.",
        )
    differing = _differing_readings(
        stored=stored, expected=_SERIES_28_EXPECTED_POWER_MW, tolerance=_SIGN_REPAIR_TOLERANCE_MW
    )
    if not differing:
        return AssetCheckResult(
            passed=True,
            description="Series 28's stored readings from 06:30 to 10:00 UTC on 25 November 2026"
            " match the expected correctly signed readings.",
        )
    message = (
        "Series 28's stored power differs from the expected correctly signed readings around its"
        " sign-change time, 08:30 UTC on 25 November 2026: "
        + "; ".join(differing)
        + ". One of two causes is at fault. If the raw power table was stored before the sign"
        " repair existed, rebuild the raw power table. If NGED has republished these readings with"
        " the correct sign, the repair has negated them a second time: remove series 28's entry"
        " from `POWER_SIGN_CORRECTED_BEFORE`, then rebuild the raw power table. The stored values"
        " look the same in both cases, so ask NGED which cause applies."
    )
    # report_check_warning never raises, so a telemetry hiccup cannot discard the check's result.
    report_check_warning(
        settings=settings, check_name="power_sign_repair_matches_expected_readings", message=message
    )
    return AssetCheckResult(passed=False, severity=AssetCheckSeverity.WARN, description=message)


@asset_check(
    asset=power_time_series_and_metadata,
    blocking=False,
    description=(
        "Warn if series 28's stored power from 06:30 to 10:00 UTC on 25 November 2026 differs from"
        " the hard-coded correctly signed readings: the raw power table was stored before the"
        " ingest began negating series 28's wrong-signed readings (the sign repair), or NGED has"
        " republished the readings with the correct sign and the repair negated them a second"
        " time."
    ),
)
def power_sign_repair_matches_expected_readings() -> AssetCheckResult:
    """Report whether series 28's stored power holds its sign-repaired readings.

    Runs alongside every ``power_time_series_and_metadata`` materialisation, hourly in
    ``power_time_series_and_metadata_job``. NGED's files hold series 28's readings with the wrong
    sign before its sign-change time, 08:30 UTC on 25 November 2026, the ``endTime`` of the first
    reading NGED stored with the correct sign. The ingest negates the readings stamped before that
    time. The check reads the 8 stored readings of series 28 from 06:30 to 10:00 UTC that day from
    the raw ``power_time_series`` Delta table and compares them with
    ``_SERIES_28_EXPECTED_POWER_MW``. When a reading is missing or differs, the check warns, names
    each differing reading, and sends a Sentry warning tagged
    ``asset_check:power_sign_repair_matches_expected_readings``. With no raw table, or no stored
    reading of series 28 in that window, the check passes, because no stored reading in the window
    can carry the wrong sign.

    Two causes give the same numbers, so the warning names both. In the first cause, the raw
    table was stored before the repair existed, because the ingest repairs only readings it has
    not yet stored. The fix is to rebuild the raw table. In the second cause, NGED has
    republished the readings with the correct sign, and a rebuild with the repair in place
    negated them a second time. The fix is to remove series 28's entry from
    ``POWER_SIGN_CORRECTED_BEFORE``, then rebuild the raw table. The check covers series 28 only,
    and only the readings around its sign-change time, so a republish that changes only older
    readings goes unnoticed.

    Cannot fail its own step: the whole body is guarded, so an unreadable table degrades to a
    warning rather than failing the hourly production run.
    """
    try:
        return _check_power_sign_repair()
    except BaseException as exc:
        # The same guard as `checks.power_data_is_fresh`, for the same reasons.
        if isinstance(exc, KeyboardInterrupt | SystemExit | DagsterExecutionInterruptedError):
            raise  # A cancelled run must cancel.
        logger.exception("Could not compare series 28's stored power with the expected readings")
        report_check_degradation(check_name="power_sign_repair_matches_expected_readings", exc=exc)
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.WARN,
            description=f"Could not compare series 28's stored power with the expected readings:"
            f" {exc!r}",
        )
