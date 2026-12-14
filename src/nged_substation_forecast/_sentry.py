"""Sentry.io telemetry: error reporting, the missed-check-in alarm, and freshness warnings.

The three mechanisms below are independent, and all are no-ops when Sentry is unconfigured, so
laptops and CI need no Sentry configuration:

- **Error telemetry** — `init_sentry` initialises the SDK once per process (a no-op unless
  ``Settings.sentry_dsn`` is set), and the `sentry_capture_failure` Dagster failure hook reports
  the real exception (with traceback) from inside the run worker, tagged `FAULT_CATEGORY_TAG` so
  an alert rule can tell a failed run from the degradation events below. It reports neither a
  cancelled run nor the bare ``RetryRequested`` wrapper around an exhausted in-band retry.
  `report_check_degradation` and `report_asset_degradation` cover the production faults the hook
  cannot see, because they never fail a run: a check, or an asset, that caught its own exception
  instead of raising. The hook is used rather than Sentry's ``LoggingIntegration`` log-to-event
  capture — which `init_sentry` explicitly disables — because Dagster logs a step failure without
  ``exc_info``, so the log-based path would yield a message-only event with no stack trace, *and*
  would fire for every ``ERROR`` log anywhere in the process (Dagster's own startup/step logs,
  ad-hoc materialisations, even a swallowed telemetry error), swamping Sentry with events the
  design never intended to send. The hook is attached to the *scheduled* asset jobs only, so it
  covers the unattended production workload; manual, backfill, and `register_experiment_job` runs
  are watched by the operator at the Dagster UI, not Sentry. `report_asset_retry` is the early
  warning for an asset that is about to retry: it sends the caught exception at *warning* level
  on the first failed attempt, so the operator learns of the fault hours before the last retry
  fails. It is called from inside the asset, so it also fires in a manual or backfill run.
- **The missed-check-in alarm** — `send_forecast_checkin` sends a
  *success-only* check-in to a Sentry cron monitor after each daily
  ``live_primary_substation_forecasts`` or ``live_solar_forecasts`` run that writes today's
  forecast, one monitor per asset. It is gated on
  ``Settings.sentry_monitor_forecasts`` (not the DSN), so a laptop with a DSN set for error
  testing never checks in to the production monitor. Sentry fires the alarm on the *absence* of a
  check-in past the margin, because a dead daemon cannot report itself. In-band run errors are
  handled by the failure hook above, never by this check-in.
- **Freshness warnings** — `report_power_freshness` forwards the ``power_data_is_fresh`` asset
  check's per-series staleness to Sentry as a *warning*-level event when any series is late.
  Gated on the DSN like error telemetry, and fingerprinted per environment so each deployment
  gets its own ongoing issue. Because a warning event models only one direction of a two-way
  state (stale vs recovered), recovery is signalled by the events *stopping* and is resolved by
  the operator — see the design page's freshness section.
  `report_check_warning` also sends a warning-level event fingerprinted per environment, but for
  another asset check's warning, carried as an exception and tagged ``asset_check`` with the
  check's name: today, ``power_sign_repair_matches_expected_readings`` when series 28's stored
  power around 08:30 UTC on 25 November 2026, when NGED's feed for series 28 switched to the
  correct sign, differs from a hard-coded copy of the correctly signed readings.

The ``environment`` tag (``Settings.sentry_environment``) separates deployments: ``production``
on the always-on box, ``<name>-laptop`` on each developer's machine. An alert rule scoped to
``environment:production`` therefore never pages for an intermittently-run laptop.

Further reading:

- [Send telemetry to
  Sentry](https://openclimatefix.github.io/nged-substation-forecast/architecture/production-deployment/#send-telemetry-to-sentry)
  — what each mechanism carries, what it means, and the tag an alert rule routes on.
- [Separating laptop telemetry from
  production](https://openclimatefix.github.io/nged-substation-forecast/architecture/production-deployment/#separating-laptop-telemetry-from-production)
  — why every deployment carries its own environment tag.
"""

import logging
from typing import TYPE_CHECKING, Final, Literal, TypedDict

import sentry_sdk
from contracts.settings import Settings
from dagster import (
    DagsterExecutionInterruptedError,
    HookContext,
    RetryRequested,
    failure_hook,
)
from sentry_sdk.crons import capture_checkin
from sentry_sdk.crons.consts import MonitorStatus
from sentry_sdk.integrations.logging import LoggingIntegration

if TYPE_CHECKING:
    from sentry_sdk._types import MonitorConfig

    # Type-only import: importing this at runtime would be circular (defs/checks.py imports
    # report_power_freshness from this module). Annotate as a string below. Deferring the pure
    # freshness core into its own module — so this could be a real import — is left until a second
    # consumer (the forecast-warnings delivery table) actually lands.
    from nged_substation_forecast.defs.checks import PowerFreshnessResult

logger = logging.getLogger(__name__)

PRIMARY_SUBSTATION_FORECAST_MONITOR_SLUG: Final[str] = "live-primary-substation-forecasts"
"""Slug of the Sentry cron monitor that ``live_primary_substation_forecasts`` checks in to."""

SOLAR_FORECAST_MONITOR_SLUG: Final[str] = "live-solar-forecasts"
"""Slug of the Sentry cron monitor that ``live_solar_forecasts`` checks in to.

The monitor shares ``PRIMARY_SUBSTATION_FORECAST_MONITOR_CONFIG``, because both assets run at
12:00 UTC and retry on the same schedule."""

PRIMARY_SUBSTATION_FORECAST_MONITOR_CONFIG: "Final[MonitorConfig]" = {  # noqa: UP037
    # DUPLICATED SCHEDULE: this crontab must match `live_primary_substation_forecasts_schedule` and
    # `live_solar_forecasts_schedule` in defs/schedules.py, because it is the cadence on which
    # Sentry expects a check-in. It is copied rather than imported because defs/schedules.py
    # imports this module for the failure hook, so importing back would be circular.
    # `test_monitor_config_schedule_matches_both_schedules` in tests/test_sentry.py fails if the
    # three crontabs drift apart.
    "schedule": {"type": "crontab", "value": "0 12 * * *"},
    "timezone": "UTC",
    "checkin_margin": 300,
}
"""The daily 12:00 UTC schedule, plus 300 minutes of grace before a day counts as missed.

The asset retries a passing storage fault every 30 minutes until about 16:00 UTC. A run then takes
a few minutes, so a day whose reads or write kept failing can still check in as late as about
16:10 UTC.
The 5-hour margin moves the alarm to 17:00 UTC, past that last retry. Only *success* check-ins are
sent, so the alarm keys off missed check-ins alone; ``max_runtime`` is omitted because it needs an
``in_progress`` check-in to time against."""

PRIMARY_SUBSTATION_FORECAST_DEGRADED_FINGERPRINT: Final[str] = (
    "nged-primary-substation-forecast-degraded"
)
"""Stable fingerprint root for the ``live_primary_substation_forecasts`` degradations.

The caller adds the kind of degradation and ``Settings.sentry_environment``, for the reason
`POWER_DATA_STALE_FINGERPRINT` gives. Each event carries a synthesised exception, which has no
stack trace, so Sentry would otherwise group on the message. The message names the ENS run, so
each day's event would open a new issue rather than add to one ongoing issue per kind."""

SOLAR_FORECAST_DEGRADED_FINGERPRINT: Final[str] = "nged-solar-forecast-degraded"
"""Stable fingerprint root for the ``live_solar_forecasts`` degradations, for the reason
``PRIMARY_SUBSTATION_FORECAST_DEGRADED_FINGERPRINT`` gives."""


def init_sentry(settings: Settings) -> None:
    """Initialise the Sentry SDK for this process, or do nothing if Sentry is disabled.

    A no-op when ``settings.sentry_dsn`` is empty (the default), so nothing is sent from laptops
    or CI unless a DSN is explicitly configured. Called once per process at import of the Dagster
    definitions module, so it runs in the daemon, the webserver, and every run worker. Never
    raises: a malformed DSN must not stop the Dagster code location from loading, or the daemon
    runs no schedule and no forecast is produced at all — the worst possible outcome for a typo in
    one environment variable, and one Sentry itself cannot alert on. ``sentry_sdk.init`` raises
    ``BadDsn`` early in ``Client.__init__``, during DSN parsing, before any global state is
    touched, so catching that failure leaves the SDK with a ``NonRecordingClient``
    (``is_active() == False``) — identical to never having called ``init`` at all. Every other
    sender in this module already treats an inactive/uninitialised client as a silent no-op, so
    none of them needs extra guarding as a consequence of this one being guarded.

    Log-to-event capture is deliberately switched off: passing a ``LoggingIntegration`` with
    ``event_level=None`` overrides the SDK's default integration (whose default ``event_level`` is
    ``ERROR``), so ``ERROR``-level log records no longer become Sentry events. Without this, every
    ``ERROR`` log anywhere in the process — Dagster's startup/step logs, ad-hoc materialisations,
    even the swallowed telemetry error in `report_power_freshness` — would be shipped as an event,
    defeating the design where *only* the six explicit senders reach Sentry: the failure hook, the
    freshness ``capture_message``, `report_check_degradation`, `report_check_warning`,
    `report_asset_degradation`, and `report_asset_retry`. Breadcrumbs (the integration's default
    ``level=INFO``) are kept, so log context still rides along with the events those senders do
    send.

    Args:
        settings: The project settings carrying the Sentry DSN, environment, and sample rate.
    """
    if not settings.sentry_dsn:
        return
    try:
        sentry_sdk.init(
            dsn=settings.sentry_dsn,
            environment=settings.sentry_environment,
            traces_sample_rate=settings.sentry_traces_sample_rate,
            send_default_pii=False,
            integrations=[LoggingIntegration(event_level=None)],
        )
    except Exception:
        # Telemetry is best-effort, but a genuine bug in here must still be visible, so log at ERROR
        # with the traceback rather than swallowing.
        logger.exception("Failed to initialise the Sentry SDK")


FAULT_CATEGORY_TAG: Final[str] = "fault_category"
"""Tag naming what kind of fault an event reports, so an alert rule can route by urgency.

Only `sentry_capture_failure` sets it — the other five senders already carry a mark of their
own. The reasoning is on the design page linked from this module's docstring; the production alert
rules key off this value, so treat it as a contract rather than a label."""

RUN_FAILED_FAULT_CATEGORY: Final[str] = "run_failed"
"""The one `FAULT_CATEGORY_TAG` value: a scheduled production job failed, so that cycle did
not run."""


@failure_hook
def sentry_capture_failure(context: HookContext) -> None:
    """Report a failed op/asset step to Sentry with its real exception and traceback.

    Runs in the run worker after a step raises, so ``context.op_exception`` is the live exception
    (traceback intact) rather than Dagster's serialized error info. Tagged
    ``fault_category=run_failed`` (see `FAULT_CATEGORY_TAG`). A no-op when Sentry is
    uninitialised (empty DSN), because ``capture_exception`` needs an active Sentry client.

    Two exceptions are treated specially, so that what reaches Sentry names the actual fault:

    - **A retry request is unwrapped to its cause.** Dagster's own ``HookContext.op_exception``
      unwraps a ``RetryRequestedFromPolicy`` but not the plain ``RetryRequested`` that ``ecmwf_ens``
      and ``power_time_series_and_metadata`` raise in-band, so an exhausted retry would otherwise
      be titled and grouped as ``RetryRequested`` — hiding, say, ``NwpRunNotYetAvailable``. The
      whole chain is serialized either way; what this fixes is the title and the grouping.
    - **A deliberate exit is not reported at all.** A cancelled or terminated run is an operator's
      decision, not a fault. ``SystemExit`` is the shape that gets this far: Dagster re-raises
      ``KeyboardInterrupt`` and ``DagsterExecutionInterruptedError`` ahead of the hook, but a
      ``SystemExit`` reaches it as an ordinary step failure. All three are named anyway, matching
      the guards in ``defs/assets.py`` and ``defs/checks.py``.

    Args:
        context: The Dagster hook context for the failed step, carrying ``op_exception``.
    """
    exception = context.op_exception
    if exception is None:
        return
    if isinstance(exception, RetryRequested) and exception.__cause__ is not None:
        exception = exception.__cause__
    # Checked *after* the unwrap, so that a wrapped interrupt is still recognised. Nothing here
    # wraps one today — every guard in `defs/` re-raises the three types — but Dagster does it
    # itself for any op carrying a `RetryPolicy`, which is exactly the trap the design page warns
    # against, so the ordering costs nothing and removes one way of falling into it.
    if isinstance(exception, KeyboardInterrupt | SystemExit | DagsterExecutionInterruptedError):
        return
    _capture_tagged(
        tag=FAULT_CATEGORY_TAG,
        value=RUN_FAILED_FAULT_CATEGORY,
        exc=exception,
        failure_note="Failed to report a failed step to Sentry",
    )


def _capture_tagged(
    tag: str,
    value: str,
    exc: BaseException,
    failure_note: str,
    fingerprint: list[str] | None = None,
    level: Literal["warning"] | None = None,
) -> None:
    """Send ``exc`` to Sentry, tagged ``tag=value`` on a scope forked so the tag cannot leak.

    Args:
        tag: Tag name to set on the forked scope.
        value: Tag value — the check or asset name.
        exc: The exception to capture.
        failure_note: Logged with the traceback if Sentry itself fails.
        fingerprint: Group every event carrying this fingerprint into one Sentry issue. Pass a
            fingerprint for a *synthesised* exception — an exception built to carry a message
            rather than caught — because a synthesised exception has no traceback, so Sentry
            falls back to grouping by exception type and message. A message naming the run or the
            slot then opens a fresh issue every time. Leave the fingerprint ``None`` for a
            genuinely caught exception, whose stack trace already groups the event.
        level: Send the event at this level instead of Sentry's default of ``error``.
    """
    try:
        with sentry_sdk.new_scope() as scope:
            scope.set_tag(key=tag, value=value)
            if fingerprint is not None:
                scope.fingerprint = fingerprint
            if level is not None:
                scope.set_level(level)
            sentry_sdk.capture_exception(exc)
    except Exception:
        # Telemetry is best-effort, but a genuine bug in here must still be visible, so log at ERROR
        # with the traceback rather than swallowing.
        logger.exception(failure_note)


def report_asset_degradation(
    asset_name: str, exc: BaseException, fingerprint: list[str] | None = None
) -> None:
    """Report an asset that degraded rather than failing, as a Sentry error event.

    Closes the same gap as `report_check_degradation` below, for an asset:
    ``power_time_series_and_metadata`` catches a failure of the ``TimeSeriesMetadata`` table upsert
    so that the power write still happens (rule 1 of
    [The
    rules](https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/inherent-stability/#the-rules)).

    A no-op when Sentry is uninitialised (empty DSN), and never raises.

    Args:
        asset_name: The Dagster asset name, attached as a ``degraded_asset`` tag so events can be
            filtered per asset. Set on an isolated scope so it cannot leak into later events.
        exc: The exception the asset degraded on.
        fingerprint: Group every event carrying this fingerprint into one ongoing Sentry issue —
            see ``_capture_tagged``. Required when ``exc`` was synthesised to carry a message
            rather than caught.
    """
    _capture_tagged(
        tag="degraded_asset",
        value=asset_name,
        exc=exc,
        failure_note=f"Failed to report the degraded {asset_name} asset to Sentry",
        fingerprint=fingerprint,
    )


def report_asset_retry(asset_name: str, exc: BaseException) -> None:
    """Warn that an asset failed in a way the asset will retry, as a Sentry warning event.

    Without this warning, an asset that retries for hours reaches Sentry only when its last retry
    fails, through `sentry_capture_failure`. Calling `report_asset_retry` on the first failed
    attempt names the cause at once ([design principle
    16](https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/design-principles/#16-a-failure-names-its-own-cause-in-the-telemetry)).

    The event carries the ``retrying_asset`` tag and not ``fault_category``, so an alert rule that
    routes on ``fault_category:run_failed`` is not triggered. The event's fingerprint is
    ``retrying_asset``, the asset name, the exception's type, and the client's environment, for the
    reason `POWER_DATA_STALE_FINGERPRINT` gives. The fingerprint holds no part of the message, which
    names the day's run, so every day an asset retries for the same reason adds to one ongoing
    issue, and the warning does not share an issue with the run-failed event that follows if every
    retry fails.

    A no-op when Sentry is uninitialised (empty DSN), and never raises.

    Args:
        asset_name: The Dagster asset name, attached as a ``retrying_asset`` tag so events can be
            filtered per asset. Set on an isolated scope so it cannot leak into later events.
        exc: The exception the asset will retry on.
    """
    _capture_tagged(
        tag="retrying_asset",
        value=asset_name,
        exc=exc,
        failure_note=f"Failed to report the retrying {asset_name} asset to Sentry",
        fingerprint=[
            "retrying_asset",
            asset_name,
            type(exc).__name__,
            str(sentry_sdk.get_client().options.get("environment")),
        ],
        level="warning",
    )


def report_check_degradation(check_name: str, exc: BaseException) -> None:
    """Report an asset check that could not evaluate its own inputs, as a Sentry error event.

    Every caller catches everything rather than raising (rule 7 of
    [The
    rules](https://openclimatefix.github.io/nged-substation-forecast/design-philosophy/inherent-stability/#the-rules)),
    so the run no longer fails and `sentry_capture_failure` no longer fires. Without this, a check
    that cannot read its own inputs would show up only as a yellow tick in Dagster's Checks view —
    and ``power_time_series_and_metadata_job`` has no cron monitor to notice the silence, so nobody
    would be told. Sending the same exception the failure hook used to send restores the signal
    without restoring the failure.

    A no-op when Sentry is uninitialised (empty DSN), like every other path here, and never raises:
    it is called from inside a check's own ``except`` handler, where a raise would escape the guard
    and fail the run outright — the very thing the handler exists to prevent.

    Args:
        check_name: The Dagster asset-check name, attached as a tag so events can be filtered per
            check. Set on an isolated scope so it cannot leak into later unrelated events.
        exc: The exception the check degraded on.
    """
    _capture_tagged(
        tag="asset_check",
        value=check_name,
        exc=exc,
        failure_note=f"Failed to report the degraded {check_name} check to Sentry",
    )


def send_forecast_checkin(settings: Settings, monitor_slug: str) -> None:
    """Send a success check-in to the Sentry cron monitor, or do nothing if disabled.

    A no-op unless ``settings.sentry_monitor_forecasts`` is set. Sends a single ``OK`` check-in,
    never ``in_progress`` or ``error``, so the alarm fires only on the *absence* of a check-in.
    Never raises: the function runs after the asset has committed its Delta write, so a raise would
    report the run as failed while the rows the asset produced sit committed.

    Args:
        settings: The project settings carrying ``sentry_monitor_forecasts``.
        monitor_slug: The Sentry monitor to check in to: `PRIMARY_SUBSTATION_FORECAST_MONITOR_SLUG`
            or `SOLAR_FORECAST_MONITOR_SLUG` in production, or a throwaway slug from a laptop.
    """
    if not settings.sentry_monitor_forecasts:
        return
    try:
        capture_checkin(
            monitor_slug=monitor_slug,
            status=MonitorStatus.OK,
            monitor_config=PRIMARY_SUBSTATION_FORECAST_MONITOR_CONFIG,
        )
        # Send now: a check-in left in the queue depends on the run worker's exit-time flush.
        sentry_sdk.flush(timeout=5)
    except Exception:
        # Telemetry is best-effort, but a genuine bug in here must still be visible, so log at ERROR
        # with the traceback rather than swallowing.
        logger.exception("Failed to send the check-in to the Sentry monitor %s", monitor_slug)


class AssetCheckWarning(Exception):
    """The exception `report_check_warning` synthesises to carry an asset check's warning.

    Sentry titles an event with its exception's type and message, so the type name tells the
    operator that a check found a fault in the data, rather than that our code raised.
    """


def report_check_warning(settings: Settings, check_name: str, message: str) -> None:
    """Send an asset check's warning to Sentry as a warning-level event.

    `report_check_degradation` reports a check that could not evaluate its inputs. This sender
    reports a check that did evaluate them and found a fault in the data. The event carries the
    same ``asset_check`` tag, so an alert rule routes both kinds of event to the same digest. The
    event's exception is an `AssetCheckWarning` built to carry ``message``. A synthesised
    exception has no stack trace for Sentry to group on, so the event is fingerprinted
    ``[check_name, settings.sentry_environment]``: every deployment gets its own ongoing Sentry
    issue, and the hourly re-reports of one fault collapse into that issue.

    A no-op when Sentry is uninitialised (empty DSN), like every other path here, and never raises:
    the caller is a check whose whole body runs under a catch-all, and a raise here would discard
    the check's evaluation and turn its warning into "could not evaluate".

    Args:
        settings: The project settings carrying the Sentry environment.
        check_name: The Dagster asset-check name, attached as the ``asset_check`` tag and used as
            the first element of the event's fingerprint.
        message: The warning the check reports, naming the series and the readings at fault.
    """
    _capture_tagged(
        tag="asset_check",
        value=check_name,
        exc=AssetCheckWarning(message),
        failure_note=f"Failed to report the {check_name} check's warning to Sentry",
        fingerprint=[check_name, settings.sentry_environment],
        level="warning",
    )


POWER_DATA_STALE_FINGERPRINT: Final[str] = "nged-power-data-stale"
"""Stable fingerprint root for the power-data staleness warning.

Combined with ``Settings.sentry_environment`` (see `report_power_freshness`) so every
deployment gets its *own* ongoing Sentry issue — Sentry's ``environment`` is a filter facet, not a
grouping dimension, so without the environment in the fingerprint every deployment (production and
each ``<name>-laptop``) would share one issue. A stable fingerprint also collapses the hourly
re-reports of an ongoing stall into that single issue rather than a fresh issue each hour."""

MAX_LATE_SERIES_IN_CONTEXT: Final[int] = 50
"""Cap on the number of late series listed in the Sentry event *context* (the structured payload).

Keeps the payload small at V2 scale (~2,500 series) where a whole-feed stall would otherwise attach
thousands of rows. The *true* late count is always carried by the ``n_late`` tag and context field,
so a capped list never makes a large stall look like a small one."""

MAX_LATE_SERIES_IN_MESSAGE: Final[int] = 20
"""Cap on the number of late series spelled out in the human-readable *message* body.

Smaller than the context cap: the message is the at-a-glance view (Sentry uses its first line as the
issue title), so it lists only the leading late series and how late each is, with an ``…and N more``
line pointing at the fuller context when it overflows."""


class _LateSeriesEntry(TypedDict):
    """One late series in the freshness event.

    Carries its id, when it was last seen (``"never"`` if it never reported), how many hours late
    it is (``None`` if it never reported), and its status.
    """

    time_series_id: int
    last_seen: str
    hours_late: float | None
    status: str


def report_power_freshness(settings: Settings, result: "PowerFreshnessResult") -> None:  # noqa: UP037
    """Forward per-series power-data staleness to Sentry as a warning, or do nothing if healthy.

    A no-op when Sentry is unconfigured (empty ``settings.sentry_dsn``) or when no series is late
    (``result.is_healthy``), so a healthy feed and an un-configured environment both stay silent.
    Sends a single ``warning``-level event fingerprinted per environment; the hourly re-reports of
    an ongoing stall collapse into one issue, and recovery is signalled by the events stopping (a
    warning event has no "resolved" counterpart — the operator resolves the issue). Never raises:
    ``power_data_is_fresh`` calls this from inside its own catch-all, so a raise here would not
    fail the run but would cost the *whole* freshness report — every late series, in the very hour
    they went late — by degrading the check to "could not evaluate". Guarding here keeps a
    telemetry hiccup from taking the evaluation down with it.

    Args:
        settings: The project settings carrying the Sentry DSN and environment.
        result: The freshness evaluation to report, reused verbatim from the asset check (never
            recomputed).
    """
    if not settings.sentry_dsn or result.is_healthy:
        return
    try:
        _capture_power_freshness_warning(settings, result)
    except Exception:
        # Catch-all is deliberate: telemetry is best-effort and must never fail the check. Log at
        # ERROR with the traceback (not a silent swallow) so a genuine bug — e.g. in the payload
        # build over result.late — is still visible.
        logger.exception("Failed to report power-data freshness to Sentry")


def _capture_power_freshness_warning(
    settings: Settings,
    result: "PowerFreshnessResult",  # noqa: UP037
) -> None:
    """Build and send the freshness warning event on an isolated Sentry scope.

    Split from `report_power_freshness` so the latter's ``try``/``except`` wraps the whole
    payload build (iterating ``result.late``), not only the network send — a bug in the payload
    is the likelier raiser than ``capture_message`` itself.
    """
    late_preview = result.late.head(MAX_LATE_SERIES_IN_CONTEXT)
    late_series: list[_LateSeriesEntry] = [
        {
            "time_series_id": row["time_series_id"],
            "last_seen": "never" if row["last_seen"] is None else str(row["last_seen"]),
            "hours_late": None if row["hours_late"] is None else round(row["hours_late"], 1),
            "status": row["status"],
        }
        for row in late_preview.iter_rows(named=True)
    ]
    with sentry_sdk.new_scope() as scope:
        scope.fingerprint = [POWER_DATA_STALE_FINGERPRINT, settings.sentry_environment]
        scope.set_tag(key="n_late", value=result.n_late)
        scope.set_tag(key="n_stale", value=result.n_stale)
        scope.set_tag(key="n_never_reported", value=result.n_never)
        scope.set_context(
            "power_freshness",
            {
                "n_late": result.n_late,
                "n_stale": result.n_stale,
                "n_never_reported": result.n_never,
                "n_series_total": result.n_series_total,
                "threshold_hours": result.threshold_hours,
                "late_series_shown": len(late_series),
                "late_series": late_series,
            },
        )
        sentry_sdk.capture_message(_freshness_message(result, late_series), level="warning")


def _freshness_message(
    result: "PowerFreshnessResult",  # noqa: UP037
    late_series: list[_LateSeriesEntry],
) -> str:
    """Compose the warning message.

    The message is a one-line summary (Sentry's issue title) followed by the leading late series
    and how late each one is.

    The per-series lines are capped at `MAX_LATE_SERIES_IN_MESSAGE`; if more series are late, a
    trailing ``…and N more`` line reports the remainder (with the fuller list in the event's
    ``power_freshness`` context). ``late_series`` is already ordered never-reported first, then
    most-stale first, so the message leads with the worst offenders.
    """
    summary = (
        f"NGED power data stale: {result.n_late}/{result.n_series_total} time series late "
        f"({result.n_stale} stale >{result.threshold_hours:.0f}h, {result.n_never} never reported)"
    )
    shown = late_series[:MAX_LATE_SERIES_IN_MESSAGE]
    lines = [summary, *(_late_series_line(entry) for entry in shown)]
    remaining = result.n_late - len(shown)
    if remaining > 0:
        lines.append(f"  …and {remaining} more (context lists up to {MAX_LATE_SERIES_IN_CONTEXT})")
    return "\n".join(lines)


def _late_series_line(entry: _LateSeriesEntry) -> str:
    """One human-readable line for a late series.

    States how many hours late the series is, or that it never reported (a null ``hours_late``
    marks a never-reported series).
    """
    hours_late = entry["hours_late"]
    if hours_late is None:
        return f"  • series {entry['time_series_id']}: never reported"
    return (
        f"  • series {entry['time_series_id']}: {hours_late:.1f}h late "
        f"(last seen {entry['last_seen']})"
    )
