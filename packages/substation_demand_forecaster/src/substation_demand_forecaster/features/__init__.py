"""The 60 input columns of Primary substation neural net v1, from the ENS summary and the power.

Every rule here reproduces the research code the neural network was trained on, value for value:
the golden tests compare each column against the bundle's fixtures. Times are period-ending
half-hour stamps, counted as a half-hour index (half-hours since 00:00 UTC on 1 September 2019,
`HALF_HOUR_INDEX_START`). The native origin O is the initialisation time of the 00Z run of the
ECMWF ensemble (ENS) plus 9 hours, and one forecast holds the valid times from O + 30 minutes to
O + 339 hours.

The weather run is the ENS run whose forecast fills the weather and trailing-weather columns. On a
normal day the weather run is the day's 00Z run. When the day's run is missing, the weather run is
an older run. The input rows after that run's last valid time then take the training mean in every
weather and trailing-weather column. With no usable run at all, the weather run is `None` and every
weather and trailing-weather column takes the training mean. The lead, calendar, sun, and lag
columns are always keyed on the day's run.

The input matrix has five groups of columns:

- the 14 ENS means and standard deviations of the weather run at the valid time, precipitation as
  `log1p` of the value clipped at zero;
- 21 date-time columns (`sun_columns` and `calendar_columns`) and 2 lead columns;
- 8 lag columns (`lag_columns`): the day and week lag of cleaned power, at least 24 hours before
  O, each as a value, a missing flag, and an age code, then the two lags' half-hour indices, which
  pick each lag's expected-weather row (`build_expected_rows`);
- the knot position of the per-Primary offset (`knot_position`);
- 14 trailing-weather columns (`trailing_weather_columns`), trailing aggregates over a series
  that holds the analysis proxy (`analysis_proxy`) up to the weather run's native origin and the
  weather run after it.
"""

from substation_demand_forecaster.features._common import (
    ANALYSIS_PROXY_LEADS,
    CALENDAR_COLUMNS,
    INPUT_STEPS,
    PRIMARY_SUBSTATION_NN_V1_COLUMNS,
    STEPS_PER_DAY,
    SUMMARY_STEPS,
    TRAILING_WEATHER_COLUMNS,
    ExpectedRows,
    InputMatrix,
)
from substation_demand_forecaster.features._expected_rows import build_expected_rows
from substation_demand_forecaster.features._input_matrix import (
    build_input_matrix,
    standardise_input_matrix,
)
from substation_demand_forecaster.features._lags import lag_columns, lag_indices
from substation_demand_forecaster.features._sun_and_calendar import calendar_columns, sun_columns
from substation_demand_forecaster.features._time import half_hour_index, native_origin
from substation_demand_forecaster.features._trailing_weather import (
    analysis_proxy,
    trailing_weather_columns,
)

__all__ = [
    "ANALYSIS_PROXY_LEADS",
    "CALENDAR_COLUMNS",
    "INPUT_STEPS",
    "PRIMARY_SUBSTATION_NN_V1_COLUMNS",
    "STEPS_PER_DAY",
    "SUMMARY_STEPS",
    "TRAILING_WEATHER_COLUMNS",
    "ExpectedRows",
    "InputMatrix",
    "analysis_proxy",
    "build_expected_rows",
    "build_input_matrix",
    "calendar_columns",
    "half_hour_index",
    "lag_columns",
    "lag_indices",
    "native_origin",
    "standardise_input_matrix",
    "sun_columns",
    "trailing_weather_columns",
]
