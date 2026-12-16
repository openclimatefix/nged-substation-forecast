"""An independent recomputation of the wind forecast, the oracle of `wind_forecaster`'s CI tests.

The pure functions `pchip`, `gelu`, `forward`, `mixture`, and `offsets` are vendored from
`reference_check.py`, which research ships in each wind bundle as the specification of the
arithmetic (experiment 818's `e00818_bundle_reference_check.py` in `nged-ml-research`). The one
change is SciPy's vectorised `erf` and `erfc` in place of `math.erf` and `math.erfc` mapped over
each element, for speed. `reference_quantiles` chains them over the whole path, from one run's
native members to the quantiles as fractions of each farm's `capacity_scale_mw`, in float64
throughout, by research's rules: a row more than 347.5 hours after the run used is masked, and its
lead is measured from the day's run.

Importable by bare name via the ``pythonpath = ["tests"]`` pytest setting.
"""

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from scipy.special import erf, erfc

SQRT2: Final[float] = math.sqrt(2.0)
COMPONENTS: Final[tuple[str, ...]] = ("wind_u_10m", "wind_v_10m", "wind_u_100m", "wind_v_100m")
LAST_LEAD_HOURS: Final[float] = 347.5
RUN_TO_STAMP_HOURS: Final[float] = 9.0


def pchip(*, x: np.ndarray, y: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Return the PCHIP interpolant (Fritsch and Carlson, as SciPy builds it) of `y` at
    `targets`."""
    h = np.diff(x)
    delta = np.diff(y, axis=0) / h[:, None]
    slope = np.zeros_like(y)
    for k in range(1, len(x) - 1):
        d0, d1 = delta[k - 1], delta[k]
        w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
        same = d0 * d1 > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            harmonic = (w1 + w2) / (w1 / d0 + w2 / d1)
        slope[k] = np.where(same, harmonic, 0.0)

    def edge(h0: float, h1: float, m0: np.ndarray, m1: np.ndarray) -> np.ndarray:
        d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        d = np.where(np.sign(d) != np.sign(m0), 0.0, d)
        return np.where((np.sign(m0) != np.sign(m1)) & (np.abs(d) > 3 * np.abs(m0)), 3 * m0, d)

    slope[0] = edge(h[0], h[1], delta[0], delta[1])
    slope[-1] = edge(h[-1], h[-2], delta[-1], delta[-2])
    index = np.clip(np.searchsorted(x, targets, side="right") - 1, 0, len(x) - 2)
    t = ((targets - x[index]) / h[index])[:, None]
    hh = h[index][:, None]
    h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
    h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
    return (
        h00 * y[index] + h10 * hh * slope[index] + h01 * y[index + 1] + h11 * hh * slope[index + 1]
    )


def gelu(*, x: np.ndarray) -> np.ndarray:
    """Return the exact (erf) GELU of `x` in float32."""
    x64 = x.astype(np.float64)
    return (0.5 * x64 * (1.0 + erf(x64 / SQRT2))).astype(np.float32)


def forward(*, x: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Return the network's 9 raw outputs for standardised inputs `x`, computed in float32."""
    h = gelu(x=x @ weights["w0"].T + weights["b0"])
    h = gelu(x=h @ weights["w1"].T + weights["b1"])
    return (h @ weights["w2"].T + weights["b2"]).astype(np.float32)


def mixture(
    *, raw: np.ndarray, log_std_clamp: tuple[float, float], k: float | np.ndarray
) -> tuple[np.ndarray, ...]:
    """Return the weights, means, and k-widened standard deviations of the 3 components."""
    logits = raw[:, :3]
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_w = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    std = np.exp(np.clip(raw[:, 6:], log_std_clamp[0], log_std_clamp[1])).astype(np.float64)
    return np.exp(log_w).astype(np.float64), raw[:, 3:6].astype(np.float64), std * k


def offsets(
    *, parts: tuple[np.ndarray, ...], levels: list[float], steps: int, half_width: float
) -> np.ndarray:
    """Return the mixture's quantile offsets by bisection on its cumulative distribution."""
    w, mean, std = parts
    out = np.empty((len(w), len(levels)))
    for column, level in enumerate(levels):
        lo, hi = np.full(len(w), -half_width), np.full(len(w), half_width)
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            z = -(mid[:, None] - mean) / std / SQRT2
            cdf = (w * 0.5 * erfc(z)).sum(axis=1)
            below = cdf < level
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        out[:, column] = 0.5 * (lo + hi)
    return out


def _summaries(
    *, native: pl.DataFrame, cell: int, init_time: datetime, targets: np.ndarray
) -> np.ndarray:
    """Return the 10 summaries at each target lead, in `weather_columns` order, from 51 members."""
    grids: dict[str, list[np.ndarray]] = {
        name: [] for name in ("speed10", "speed100", "dir_sin", "dir_cos", "temp")
    }
    for member in range(51):
        stamps = native.filter(
            (pl.col("h3_index") == cell) & (pl.col("ensemble_member") == member)
        ).sort("valid_time")
        hours = (stamps["valid_time"] - init_time).dt.total_microseconds().to_numpy() / 3.6e9
        values = stamps.select(list(COMPONENTS)).to_numpy().astype(np.float64)
        inter = pchip(x=hours, y=values, targets=targets)
        grids["speed10"].append(np.hypot(inter[:, 0], inter[:, 1]))
        grids["speed100"].append(np.hypot(inter[:, 2], inter[:, 3]))
        bearing = (np.arctan2(inter[:, 2], inter[:, 3]) * 180 / math.pi + 180) % 360
        grids["dir_sin"].append(np.sin(bearing * math.pi / 180))
        grids["dir_cos"].append(np.cos(bearing * math.pi / 180))
        grids["temp"].append(
            np.interp(targets, hours, stamps["temperature_2m"].to_numpy().astype(np.float64))
        )
    columns = []
    for name in ("speed10", "speed100", "dir_sin", "dir_cos", "temp"):
        grid = np.stack(grids[name], axis=1)
        columns += [grid.mean(axis=1), grid.std(axis=1)]
    return np.stack(columns, axis=1)


def reference_quantiles(
    *,
    bundle: Path,
    native: pl.DataFrame,
    nwp_init_time: datetime,
    weather_init_time: datetime | None,
) -> pl.DataFrame:
    """Return research's quantiles of every farm and half-hour, as fractions of the farm's scale.

    Args:
        bundle: The bundle directory.
        native: The whole native run at `weather_init_time`, all 51 members, in each farm's cell.
        nwp_init_time: The day's 00Z run.
        weather_init_time: The run used, or `None` for no run.

    Returns:
        `time_series_id`, `valid_time`, `masked` (Boolean), `std__<column>` for each input column,
        and `q<i>` for each of the 13 levels.
    """
    config = json.loads((bundle / "config.json").read_text())
    wind = config["components"]["wind_s"]
    readout = wind["mixture_readout"]
    component = bundle / "components" / "wind_s"
    columns_file = json.loads((component / "columns.json").read_text())
    columns, fill = columns_file["columns"], np.array(columns_file["fill_values"])
    standard = json.loads((component / "standardisers.json").read_text())
    index = json.loads((component / "weights_index.json").read_text())["seeds"]
    weights = [dict(np.load(component / "weights" / entry["file"])) for entry in index.values()]
    origin = nwp_init_time + timedelta(hours=12)
    times = [origin + timedelta(minutes=30 * step) for step in range(1, 672)]
    farms = json.loads((bundle / "farms.json").read_text())["farms"]
    frames = []
    for farm in farms:
        run_hours = (
            np.full(len(times), np.inf)
            if weather_init_time is None
            else np.array([(t - weather_init_time) / timedelta(hours=1) for t in times])
        )
        masked = run_hours > LAST_LEAD_HOURS
        day_hours = np.array([(t - nwp_init_time) / timedelta(hours=1) for t in times])
        lead = np.where(masked, day_hours, run_hours) - RUN_TO_STAMP_HOURS
        weather = np.tile(fill, (len(times), 1))
        if weather_init_time is not None and (~masked).any():
            weather[~masked] = _summaries(
                native=native,
                cell=farm["h3_cell"],
                init_time=weather_init_time,
                targets=run_hours[~masked],
            )
        design = {name: weather[:, i] for i, name in enumerate(wind["weather_columns"])}
        design |= {
            "lead_sin_24h": np.sin(2 * math.pi * lead / 24.0),
            "lead_cos_24h": np.cos(2 * math.pi * lead / 24.0),
            "lead_hours_over_100": lead / 100.0,
            "masked": masked.astype(np.float64),
        }
        for other in farms:
            is_farm = other["time_series_id"] == farm["time_series_id"]
            design[other["input_column"]] = np.full(len(times), float(is_farm))
        raw = np.stack([design[name] for name in columns], axis=1)
        x = (raw - np.array(standard["mean"])) / np.array(standard["std"])
        k = np.where(
            masked, wind["widening_constant_k_masked"], wind["widening_constant_k_full_weather"]
        )[:, None]
        per_seed = []
        for seed_weights in weights:
            out = forward(x=x.astype(np.float32), weights=seed_weights)
            before = standard["constant"] + offsets(
                parts=mixture(raw=out, log_std_clamp=tuple(readout["log_std_clamp"]), k=k),
                levels=wind["quantile_levels"],
                steps=readout["bisection_steps"],
                half_width=readout["bisection_half_width"],
            )
            per_seed.append(np.sort(np.clip(before, 0.0, wind["quantile_cap"]), axis=1))
        served = np.sort(np.clip(np.mean(per_seed, axis=0), 0.0, wind["quantile_cap"]), axis=1)
        frames.append(
            pl.DataFrame(
                {
                    "time_series_id": [farm["time_series_id"]] * len(times),
                    "valid_time": times,
                    "masked": masked,
                    **{f"std__{name}": x[:, i] for i, name in enumerate(columns)},
                    **{f"q{i}": served[:, i] for i in range(served.shape[1])},
                }
            )
        )
    return pl.concat(frames).cast({"time_series_id": pl.Int32}).sort("time_series_id", "valid_time")
