# Cleaning the trial-area telemetry

> **Status: 🚧 Planned (v0.4).** Epic:
> [#150](https://github.com/openclimatefix/nged-substation-forecast/issues/150). Clean historical
> dataset: [#734](https://github.com/openclimatefix/nged-substation-forecast/issues/734);
> shape-change detection:
> [#553](https://github.com/openclimatefix/nged-substation-forecast/issues/553).

**The faults to clean are catalogued in [NGED's network and its
data](../background/network.md#data-quality-in-the-trial-area); this page holds what has since been
measured about them and what that implies for the cleaning step.** Versions 0.1 to 0.3 train on and
forecast from telemetry that is uncleaned apart from the timestamp repair below and one example
rule that drops a substation's zero readings, so every other finding here is currently absorbed by
the models rather than removed.

**See also [A staged probabilistic forecast](staged-probabilistic-forecast.md)**, which proposes
large residuals against stage 1 as a layer after the rule-based cleaning.

## Cleaning rules go in one function, and flag rows rather than delete them

**Every cleaning rule is one more branch in `nged_data.cleaning.flag_nged_power`.** The
`clean_nged_power_data` Dagster asset calls that function with the whole raw `power_time_series`
table and the `TimeSeriesMetadata` table, whenever NGED has delivered new data (about four times a
day) or a cleaning rule or the `TimeSeriesMetadata` table has changed. The asset writes the result
over the `cleaned_power_time_series` Delta table. The cleaned table holds every raw row, plus a nullable
`drop_reason` column that is null for a row that passed and otherwise names the rule that flagged
the row. Training, cross-validation (CV) prediction, live forecasting, eligibility, effective
capacity, the leaderboard's `metrics`, and the two dashboards read only the rows whose `drop_reason`
is null, through `nged_data.storage.scan_cleaned_power`. The raw table is never modified, so
changing a rule means re-running one asset over data already on disk.

**The `flag_nged_power` docstring says how to add a rule and what the asset reports about the rows
a rule flags.** Read the docstring on the
[API page](https://openclimatefix.github.io/nged-substation-forecast/api/nged_data/#nged_data.cleaning.flag_nged_power).

**There are two rules today: `initial_analogue_noise` and `substation_zero`.** The first
rule, `initial_analogue_noise`, flags the first 90 days' worth of datapoints. This ensures
we cut off at least 2 months of data after the meter becomes operational, even if early
timestamps have significant gaps in calendar time. This also means that a time series that
has less than 30 \* 3 \* 24 \* 2 = 4,320 datapoints will be flagged in its entirety and not
used for training.

The second rule, `substation_zero`, flags a reading of exactly 0 from a `Primary`, `BSP`, or `GSP`
series, because a substation almost never truly reads zero. On the V1 data as of 2026-10-05,
`substation_zero` flags 5,363 of the 2,140,331 rows from the 20 substation
series, about 0.25%, and no generator rows. As of 2026-11-10, as `initial_analogue_noise` flag has
been introduced as a prevailing flag, this figure goes down to 0.10%.

**A failed cleaning run leaves every reader on the last good cleaned table.** The asset fails
loudly, and the job's Sentry failure hook reports the failure. The next hourly run rebuilds again,
because a failed rebuild leaves the old raw version recorded. The `cleaned_power_keeps_up_with_raw`
asset check warns when the cleaned table is 2 or more raw commits behind.

**The asset rewrites the whole cleaned table, and appending only new rows is not built.** At V1 a
measured rewrite took 1.4 seconds. At V2 (about 2,500 series) the asset will rewrite a few
gigabytes, and how long that rewrite takes has not been measured.

## A generator's commissioning ramp has to be cut, and one cut-off is already known

**The site labelled E in the [beam/diffuse
results](https://openclimatefix.github.io/nged-ml-research/studies/beam-diffuse-split/) produced
less than its capacity record says until
6 October 2024, so rows before that date do not describe the plant that exists now.** The site
climbed to its settled output through eight months of discrete steps, each held for days at a time —
the step levels, the evidence and the figure are under [how a new solar farm reaches full output in
stages](../background/network.md#a-new-solar-farm-reaches-full-output-in-stages-over-months). Which
series carries the label is recorded in the private data store rather than here, because this page
is published.

**Use 6 October 2024 as the cut-off, and treat it as a bracket rather than a sharp date.** The step
is fitted from daily output ratios, and the winter that follows it carries a fifth of summer's
usable half-hours, so anywhere between October 2024 and March 2025 fits the data equally well. The
earliest date in that bracket keeps the most rows, and every later date would remove more. A
cleaning step that hard-codes the cut-off should say which bracket it came from, so that a later
re-measurement can move it without anyone having to rediscover why it was there.

**The beam/diffuse study removes those rows rather than masking them out of training alone,
and the same reasoning applies here.** A curtailed hour can be kept and scored against the cap the
operator set. Nothing in the record says what fraction of an array was energised on a given day, so
a commissioning hour has no ceiling to compare a prediction against.

## NGED's power timestamps ran half an hour late, and the ingest repairs them

**Every reading NGED stamped before 08:30 UTC on 26 March 2026 describes the half-hour before the
half-hour its label names. The ingest moves those readings 30 minutes earlier.** NGED report that
the fault stops at that instant, and the instant comes from that report rather than being fitted
from the readings. Three independent measurements are consistent with it: two compare a clear day's
output against the sun's own position, and the third compares the power against satellite
irradiance. The evidence is in the
[beam/diffuse
appendix](https://openclimatefix.github.io/nged-ml-research/studies/beam-diffuse-split/#the-power-timestamps-before-26-march-2026-are-half-an-hour-late).
`PowerTimeSeries.correct_late_timestamps` applies the repair in `nged_data.read_nged_json`.
`PowerTimeSeries.time` therefore marks the end of the observation period for every stored row.

**The repair runs at the ingestion boundary rather than in feature engineering. Running the repair
there trades away
[design principle 15](../design-philosophy/design-principles.md#15-transform-data-in-feature-engineering-not-in-the-ingest-unless-it-saves-a-lot-of-storage).**
What the repair buys is that the `PowerTimeSeries` contract stays a true account of the table it
governs, so no consumer has to know whether a row was stamped before or after 08:30 UTC on 26 March
2026. What the repair costs is that changing the rule means rebuilding the table from NGED's bucket
rather than editing a function. That cost is accepted because rebuilding is already the maintenance
route for this table.

**The repair applies to every series, because of how NGED build the power feed rather than because
every series was measured to be late.** NGED report that they convert every series in the trial area
through one code path, so no series can have escaped the fault. That report is what the fleet-wide
scope rests on, because the three measurements cover the six metered solar farms alone. Each
measurement needs a series whose output follows the sun. A substation load profile has no
equivalent.

**A repaired series carries no reading at 08:00 UTC on 26 March 2026.** The last late reading is
stamped 08:00 and moves to 07:30, while the first correct reading is stamped 08:30. NGED therefore
never published the half-hour ending at 08:00.

**The gap is left as a gap, because interpolating would invent a measurement nobody took.** No
consumer of the stored power table needs a gapless half-hourly grid: the lag features join on time,
the rolling means use `rolling_mean_by`, and eligibility reads only each series' first and last
reading.

**Should NGED republish their history already corrected, the repair has to be removed before the
next rebuild.** NGED have not republished that history so far: every file the ingest reads today
still carries the late timestamps. A republished file is indistinguishable from the file it replaces
when read on its own, so detecting the change needs
[#804](https://github.com/openclimatefix/nged-substation-forecast/issues/804).

## NGED stored one grid supply point with the wrong sign, and our ingest repairs it

**Every reading of series 28 (Bicker Fen 132kV, a grid supply point) whose `endTime` in NGED's JSON
is before 08:30 UTC on 25 November 2026 has the wrong sign, and our ingest negates those readings.**
Our ingest is the `power_time_series_and_metadata` Dagster asset, which parses NGED's files in
`nged_data.read_nged_json` and stores each reading's `endTime` as `time`. We call 08:30 UTC on 25
November 2026 series 28's sign-change time: it is the `endTime` of the first reading NGED stored
with the correct sign. NGED confirmed the sign-change time, and the stored values agree: the reading
with `endTime` 08:00 that day is -91.5 MW and the reading with `endTime` 08:30 is +89.4 MW.
`PowerTimeSeries.correct_wrong_signs` applies the repair, using the per-series sign-change times in
`POWER_SIGN_CORRECTED_BEFORE`.

**The repair changes only series 28, the only series NGED has reported with the fault.** The
`POWER_SIGN_CORRECTED_BEFORE` mapping lists each affected series with its own sign-change time, so
repairing another series with the same fault takes one more entry in that mapping.

**The raw `power_time_series` Delta table already holds the wrong-sign readings, so it has to be
rebuilt from NGED's bucket.** Our ingest skips readings it has already stored, so the repair changes
only readings the ingest has not yet stored. NGED's files still carry the wrong sign, so a rebuild
with the repair in place stores the corrected values. Rebuilding is the same maintenance route as
for the timestamp repair above. The `clean_nged_power_data` asset recomputes `cleaned_power_time_series`
whenever the raw table's identity or version changes, so a rebuilt raw table is followed by a
recomputed cleaned table.

**Should NGED republish history with the correct sign, the series 28 entry in
`POWER_SIGN_CORRECTED_BEFORE` has to be removed before the next rebuild, or our ingest would negate
readings NGED had already corrected.** NGED produced the readings before the sign-change time
with one query and the readings from the sign-change time onwards with a new query, which fixed the
sign. An old file regenerated with the new query would therefore already carry the correct sign.

**The `power_sign_repair_matches_expected_readings` Dagster check warns when series 28's stored
power around the sign-change time differs from a hard-coded copy of the correctly signed
readings.** Two causes store the same wrong-signed readings, so the check cannot tell them apart: a
raw table stored before the repair existed, and a rebuild that negated republished readings a second
time. The check reads only the 8 readings from 06:30 to 10:00 UTC that day, so a republish that
changes only older readings goes unnoticed. The detector proposed in [issue #804 (Detect a future
silent change to NGED's power-stamp
alignment)](https://github.com/openclimatefix/nged-substation-forecast/issues/804) looks for a
republish that changes the readings' timestamps, so it would not see a republish that keeps the
timestamps and changes only the sign. [Issue #1734 (Remove the series 28 sign repair and its check
once NGED's history is
corrected)](https://github.com/openclimatefix/nged-substation-forecast/issues/1734) tracks removing
the repair once NGED republishes series 28 with the correct sign.

## Detecting a ramp needs a reference series, not a threshold

**A part-built solar farm under a clear sky produces exactly what a whole solar farm produces under
cloud, so no threshold on a single series separates them.** Dividing a site's output by the median
output of its neighbours cancels cloud, season and time of day, and leaves the plateaus visible; a
clear-sky irradiance model would do the same job where no neighbour is available. That requirement
is what makes ramp detection a different job from the false-zero and stuck-value detections, which
each look at one series alone.

**This is the same detection problem as [#553](https://github.com/openclimatefix/nged-substation-forecast/issues/553)**,
which asks how to notice a feed that keeps reporting while what it measures changes underneath. A
commissioning ramp is that fault run forwards; a generator switching off behind a monitored
substation is the same fault run backwards. Both are invisible to a freshness check and both show
up as a step in error against a reference.

## The export cap is a mask on the target, not a cleaning rule

**An hour in which the network operator capped a generator's export is a real measurement of a real
export, so it is not dirty data.** It belongs out of a *training* target, because no weather feature
can explain a network instruction. The cap is a mask on the target and never a feature. The cap in
force at a future valid time is not known when the forecast is made, so giving the cap to a
forecasting model is the fault the [lookahead-bias
guardrails](../cross-validation/model-configuration.md#lookahead-bias-guardrails) exist to prevent.
A cleaning step that deleted capped hours from the stored telemetry would throw away what actually
happened on the network.

**One generator in the trial area is connected under active network management, and NGED has
confirmed there are no others**, so within the trial area a missing setpoint record means a
generator that ran free. That confirmation does not carry to the wider rollout, where the
population of flexible connections has to be established again.
