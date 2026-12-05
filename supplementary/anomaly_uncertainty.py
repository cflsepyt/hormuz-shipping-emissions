"""Uncertainty of monthly-mean anomaly maps built from serially correlated days.

The monthly value shown in each map title is the area-weighted (cos-latitude)
ocean mean of the monthly anomaly map, i.e. of the per-pixel mean of the daily
anomaly maps.  Its 95% confidence interval comes from a circular block
bootstrap over calendar days (Kunsch, 1989; Politis and Romano, 1992): whole
daily maps are resampled in blocks of consecutive days, so the correlation
between consecutive days is kept.  Each resample rebuilds the per-pixel
monthly means and their area-weighted mean, so the interval belongs to the
same number shown in the title.

The block length follows Wilks (1997, J. Climate, 10, 65-82), using a lag-1
autocorrelation of the daily domain-mean anomalies pooled over all plotted
months.  An AR(1) effective sample size interval (Wilks, Statistical Methods
in the Atmospheric Sciences, Sect. 5.2.4) of the daily domain-mean series is
also calculated as an approximate cross-check.
"""

import math

import numpy as np
import pandas as pd
from scipy import stats


CONFIDENCE = 0.95
# Interval shown in the map titles: "bootstrap" (circular block bootstrap)
# or "ar1" (AR(1) effective-sample-size t interval; more conservative here).
TITLE_INTERVAL = "bootstrap"
N_BOOT = 5000
BOOT_CHUNK = 500
SEED = 20260101
MAX_LAG1 = 0.95


# ============================================================
# Daily map stacks and area-weighted means
# ============================================================

def calendar_stack(daily_maps, year, month, n_pixels):
    """Stack {date: 1-D pixel array} on the month's calendar.

    Returns an array of shape (days_in_month, n_pixels).  Missing days are
    rows of NaN, so that "consecutive" means consecutive calendar days.
    """
    days = pd.Period(f"{year}-{month:02d}").days_in_month
    stack = np.full((days, n_pixels), np.nan)
    for date, values in daily_maps.items():
        date = pd.Timestamp(date)
        if date.year == year and date.month == month:
            stack[date.day - 1] = values
    return stack


def map_mean(sums, counts, weights):
    """Area-weighted mean over pixels of the per-pixel means ``sums/counts``.

    Works on arrays of shape (..., n_pixels).  Pixels with zero count are
    left out.  Returns NaN where no pixel has data.
    """
    observed = counts > 0
    pixel_mean = np.divide(
        sums, counts, out=np.zeros_like(sums, dtype=float), where=observed
    )
    weight = np.where(observed, weights, 0.0)
    total = weight.sum(axis=-1)
    weighted = (weight * pixel_mean).sum(axis=-1)
    return np.where(total > 0, weighted / np.where(total > 0, total, 1.0), np.nan)


def daily_domain_means(stack, weights):
    """Area-weighted mean of each day's observed pixels (NaN on missing days)."""
    finite = np.isfinite(stack)
    return map_mean(np.where(finite, stack, 0.0), finite.astype(float), weights)


def latitude_weights(latitudes, use_area_weight=True):
    """Cos-latitude area weights (or ones) for the given pixel latitudes."""
    latitudes = np.asarray(latitudes, dtype=float)
    if not use_area_weight:
        return np.ones(latitudes.shape)
    return np.cos(np.deg2rad(latitudes))


# ============================================================
# Serial correlation
# ============================================================

def pooled_lag1(series_list):
    """Lag-1 autocorrelation pooled over several monthly daily series.

    Each month's own mean is removed, so differences between months do not
    look like persistence.  Only pairs of valid consecutive calendar days
    count.  Removing each month's mean biases r1 low by about (1 + 4 rho)/n
    (Kendall), and that bias is corrected here using the mean number of valid
    days per month.  The result is clipped to [0, MAX_LAG1].
    """
    products, squares = [], []
    lengths = []
    for series in series_list:
        series = np.asarray(series, dtype=float)
        valid = np.isfinite(series)
        if valid.sum() < 3:
            continue
        deviation = series - series[valid].mean()
        pair = valid[:-1] & valid[1:]
        products.append(deviation[:-1][pair] * deviation[1:][pair])
        squares.append(deviation[valid] ** 2)
        lengths.append(valid.sum())

    if not lengths:
        return 0.0

    products = np.concatenate(products)
    squares = np.concatenate(squares)
    if products.size == 0 or squares.sum() == 0:
        return 0.0

    r1 = products.mean() / squares.mean()
    n = float(np.mean(lengths))
    if n > 4:
        r1 = (r1 + 1.0 / n) / (1.0 - 4.0 / n)
    return float(np.clip(r1, 0.0, MAX_LAG1))


def effective_sample_size(n, r1):
    """AR(1) effective sample size for a mean: n (1 - r1) / (1 + r1)."""
    return n * (1.0 - r1) / (1.0 + r1)


def wilks_block_length(n, r1):
    """Block length L solving L = (n - L + 1)^((2/3)(1 - n'/n)) (Wilks, 1997)."""
    if n < 2 or r1 <= 0:
        return 1
    exponent = (2.0 / 3.0) * (1.0 - effective_sample_size(n, r1) / n)
    length = 1.0
    for _ in range(100):
        updated = max(n - length + 1.0, 1.0) ** exponent
        if abs(updated - length) < 1e-6:
            break
        length = updated
    return int(np.clip(round(length), 1, n))


# ============================================================
# Confidence intervals
# ============================================================

def ar1_interval(series, r1, confidence=CONFIDENCE):
    """Half-width of the t interval that uses the AR(1) effective sample size."""
    values = np.asarray(series, dtype=float)
    values = values[np.isfinite(values)]
    n = values.size
    n_eff = effective_sample_size(n, r1)
    if n < 3 or n_eff <= 1:
        return np.nan, n_eff
    standard_error = values.std(ddof=1) / math.sqrt(n_eff)
    quantile = stats.t.ppf(0.5 + confidence / 2.0, n_eff - 1.0)
    return float(quantile * standard_error), float(n_eff)


def map_block_bootstrap(
    stack,
    weights,
    block_length,
    confidence=CONFIDENCE,
    n_boot=N_BOOT,
    seed=SEED,
):
    """Percentile interval of the map mean from a circular block bootstrap.

    ``stack`` has shape (days, pixels) with NaN rows on missing days.  Each
    resample rebuilds the month from randomly chosen blocks of
    ``block_length`` consecutive calendar days, wrapping from the end of the
    month back to its start (Politis and Romano, 1992) so every day is drawn
    equally often.  The per-pixel monthly means and their area-weighted mean
    are then recalculated, exactly as for the plotted map.
    """
    days = stack.shape[0]
    finite = np.isfinite(stack)
    if finite.any(axis=1).sum() < 3:
        return np.nan, np.nan

    values = np.where(finite, stack, 0.0)
    counts = finite.astype(float)

    length = int(np.clip(block_length, 1, days))
    n_blocks = int(np.ceil(days / length))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, days, size=(n_boot, n_blocks))
    index = (
        (starts[:, :, None] + np.arange(length)) % days
    ).reshape(n_boot, -1)[:, :days]

    # How many times each calendar day appears in each resample.
    multiplicity = np.zeros((n_boot, days))
    np.add.at(multiplicity, (np.arange(n_boot)[:, None], index), 1.0)

    means = np.empty(n_boot)
    for start in range(0, n_boot, BOOT_CHUNK):
        chunk = multiplicity[start:start + BOOT_CHUNK]
        means[start:start + BOOT_CHUNK] = map_mean(
            chunk @ values, chunk @ counts, weights
        )
    means = means[np.isfinite(means)]

    tail = 100.0 * (1.0 - confidence) / 2.0
    lower, upper = np.percentile(means, [tail, 100.0 - tail])
    return float(lower), float(upper)


def monthly_uncertainty(stacks_by_month, label="", year=2026):
    """Map mean and 95% CI for each month.

    ``stacks_by_month`` maps month -> (stack, weights), where ``stack`` is the
    (days, pixels) array from ``calendar_stack`` and ``weights`` holds each
    pixel's area weight.

    Returns {month: dict(mean, half_width, lower, upper, boot_half, ar1_half,
    n, n_eff, block_length, r1)}.  ``mean`` is the area-weighted mean of the
    monthly anomaly map.  ``half_width`` is the value shown as "±" in the
    titles: half the bootstrap percentile interval, or the AR(1) half-width
    when TITLE_INTERVAL = "ar1".
    """
    if TITLE_INTERVAL not in ("bootstrap", "ar1"):
        raise ValueError(f"Unknown TITLE_INTERVAL: {TITLE_INTERVAL!r}")

    prepared = {}
    for month, (stack, weights) in stacks_by_month.items():
        stack = np.asarray(stack, dtype=float)
        weights = np.broadcast_to(np.asarray(weights, dtype=float), stack.shape[1:])
        observed = np.isfinite(stack).any(axis=0)
        prepared[month] = (stack[:, observed], weights[observed])

    daily = {
        month: daily_domain_means(stack, weights)
        for month, (stack, weights) in prepared.items()
    }
    r1 = pooled_lag1(daily.values())

    print(
        f"\n{label} monthly-mean uncertainty "
        f"(pooled lag-1 autocorrelation r1 = {r1:.2f}; "
        f"titles use {TITLE_INTERVAL})",
        flush=True,
    )
    print(
        "  month   mean      boot 95% CI              +/-boot   +/-AR(1)  "
        "n   n_eff  L",
        flush=True,
    )

    results = {}
    for month, (stack, weights) in prepared.items():
        finite = np.isfinite(stack)
        mean = float(map_mean(
            np.where(finite, stack, 0.0).sum(axis=0),
            finite.sum(axis=0).astype(float),
            weights,
        ))
        n = int(finite.any(axis=1).sum())
        length = wilks_block_length(n, r1)
        lower, upper = map_block_bootstrap(
            stack, weights, length, seed=SEED + 100 * year + month
        )
        ar1_half, n_eff = ar1_interval(daily[month], r1)
        boot_half = (upper - lower) / 2.0
        results[month] = {
            "mean": mean,
            "half_width": boot_half if TITLE_INTERVAL == "bootstrap" else ar1_half,
            "lower": lower,
            "upper": upper,
            "boot_half": boot_half,
            "n": n,
            "n_eff": n_eff,
            "ar1_half": ar1_half,
            "block_length": length,
            "r1": r1,
        }
        print(
            f"  {month:>5d}  {mean:9.4f}  [{lower:9.4f}, {upper:9.4f}]  "
            f"{boot_half:8.4f}  {ar1_half:8.4f}  "
            f"{n:3d}  {n_eff:5.1f}  {length:d}",
            flush=True,
        )
    return results


# ============================================================
# Title formatting
# ============================================================

def ci_decimals(half_widths, significant=1, default=2):
    """Decimals for one figure, set by its smallest finite half-width.

    That half-width is rounded to ``significant`` significant figures.  With
    ``significant=1``, a leading digit of 1 gets 2 significant figures.  Every
    panel then uses the same precision.
    """
    finite = [h for h in half_widths if np.isfinite(h) and h > 0]
    if not finite:
        return default
    smallest = min(finite)
    decimals = (significant - 1) - int(math.floor(math.log10(smallest)))
    if significant == 1 and round(smallest * 10**decimals) == 1:
        decimals += 1
    return max(decimals, 0)


def format_mean_ci(mean, half_width, decimals=2):
    """Format 'mean ± half' with a fixed number of decimals."""
    if not np.isfinite(mean):
        return "n/a"
    if not np.isfinite(half_width):
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} ± {half_width:.{decimals}f}"
