"""Plot ocean-only OMI SO2 time series and spatial anomalies.

The figure styling and analysis periods follow
``plot_no2_so2_ocean_only.py``.  Input files are the monthly OMI CSV files
in ``config.OMI_DIR``; their ``value`` column is in Dobson units (DU).
"""

from pathlib import Path
from time import perf_counter

import matplotlib

# This is a batch plotting script; it must not require Qt/X11.
matplotlib.use("Agg")

import cartopy.io.shapereader as shpreader
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.prepared import prep


# ============================================================
# Settings
# ============================================================

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

OMI_DIR = config.OMI_DIR
FIG_DIR = config.FIG_DIR
CSV_DIR = config.TABLE_DIR

BBOX = config.HORMUZ_BBOX  # lon_min, lon_max, lat_min, lat_max
HIST_YEARS = range(2022, 2026)

START = pd.Timestamp("2026-01-28", tz="UTC")
END = pd.Timestamp("2026-08-31", tz="UTC")

USE_AREA_WEIGHT = True
VALID_MIN = -5.0

PERIODS = [
    ("Pre-event", "2026-01-28", "2026-02-27", "#DCF5F7"),
    ("Disruption", "2026-02-28", "2026-03-31", "#F9D5D3"),
    ("Recovery", "2026-04-01", "2026-08-31", "#D8EFD3"),
]

HIST_COLORS = ["#bdd7e7", "#6baed6", "#3182bd", "#08519c"]
OCEAN_MASK_CACHE = config.MASK_DIR / (
    f"omi_ocean_mask_{BBOX[0]}_{BBOX[1]}_{BBOX[2]}_{BBOX[3]}.csv"
)

FIG_DIR.mkdir(parents=True, exist_ok=True)
CSV_DIR.mkdir(parents=True, exist_ok=True)
config.MASK_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Data preparation
# ============================================================

def elapsed_text(seconds):
    """Format a duration for concise progress messages."""
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return (
        f"{hours:d}h {minutes:02d}m {seconds:02d}s"
        if hours
        else f"{minutes:d}m {seconds:02d}s"
    )


def read_omi():
    """Read, validate, subset, and de-duplicate all OMI CSV files."""
    files = sorted(OMI_DIR.glob("so2_*.csv"))
    if not files:
        raise FileNotFoundError(f"No so2_*.csv files found in {OMI_DIR}")

    started = perf_counter()
    print(f"[OMI SO2] Reading {len(files)} files from {OMI_DIR}...", flush=True)
    frames = []
    required = {"lat", "lon", "value", "date"}

    for path in files:
        frame = pd.read_csv(path, usecols=lambda col: col in required)
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    data["date"] = pd.to_datetime(data["date"], utc=True, errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")

    lon_min, lon_max, lat_min, lat_max = BBOX
    data = data[
        data["lon"].between(lon_min, lon_max)
        & data["lat"].between(lat_min, lat_max)
        & data["date"].notna()
        & data["value"].notna()
        & (data["value"] > VALID_MIN)
    ].copy()

    # A small number of input rows repeat the same cell on the same day.
    # Collapse those first so they do not receive extra weight.
    data = (
        data.groupby(["date", "lat", "lon"], as_index=False, sort=False)["value"]
        .mean()
    )
    print(
        f"[OMI SO2] Loaded {len(data):,} valid cell-days spanning "
        f"{data['date'].min().date()} to {data['date'].max().date()} in "
        f"{elapsed_text(perf_counter() - started)}",
        flush=True,
    )
    return data


def build_ocean_cells(data):
    """Return one row per observed grid cell with an ocean/land flag."""
    cells = data[["lat", "lon"]].drop_duplicates().sort_values(["lat", "lon"])

    if OCEAN_MASK_CACHE.exists():
        cached = pd.read_csv(OCEAN_MASK_CACHE)
        required = {"lat", "lon", "is_ocean"}
        if required.issubset(cached.columns):
            candidate = cells.merge(cached[list(required)], on=["lat", "lon"], how="left")
            if candidate["is_ocean"].notna().all():
                candidate["is_ocean"] = candidate["is_ocean"].astype(bool)
                print(f"[mask] Loaded OMI ocean mask: {OCEAN_MASK_CACHE}", flush=True)
                return candidate

        print(f"[mask] Ignoring incomplete cache: {OCEAN_MASK_CACHE}", flush=True)

    started = perf_counter()
    print("[mask] Building 10 m-resolution OMI ocean mask...", flush=True)
    try:
        land_path = shpreader.natural_earth("10m", "physical", "land")
    except Exception as exc:
        raise RuntimeError(
            "Cartopy could not obtain its Natural Earth 10 m land data. "
            "Install/cache that dataset, then rerun the script."
        ) from exc

    land_geometry = unary_union(list(shpreader.Reader(land_path).geometries()))
    lons = cells["lon"].to_numpy()
    lats = cells["lat"].to_numpy()

    if hasattr(shapely, "contains_xy"):
        shapely.prepare(land_geometry)
        is_land = shapely.contains_xy(land_geometry, lons, lats)
    else:
        land = prep(land_geometry)
        is_land = np.array([
            land.contains(Point(lon, lat)) for lon, lat in zip(lons, lats)
        ])

    cells = cells.copy()
    cells["is_ocean"] = ~is_land
    cells.to_csv(OCEAN_MASK_CACHE, index=False)
    print(
        f"[mask] Found {cells['is_ocean'].sum():,} ocean cells out of "
        f"{len(cells):,} observed cells in {elapsed_text(perf_counter() - started)}; "
        f"cached at {OCEAN_MASK_CACHE}",
        flush=True,
    )
    return cells


def weighted_mean(values, latitudes):
    """Cosine-latitude-weighted mean, ignoring non-finite values."""
    values = np.asarray(values, dtype=float)
    weights = (
        np.cos(np.deg2rad(np.asarray(latitudes, dtype=float)))
        if USE_AREA_WEIGHT
        else np.ones(values.shape, dtype=float)
    )
    valid = np.isfinite(values) & np.isfinite(weights)
    if not valid.any() or weights[valid].sum() == 0:
        return np.nan
    return np.average(values[valid], weights=weights[valid])


def weighted_std(values, latitudes):
    """Cosine-latitude-weighted population standard deviation."""
    values = np.asarray(values, dtype=float)
    weights = (
        np.cos(np.deg2rad(np.asarray(latitudes, dtype=float)))
        if USE_AREA_WEIGHT
        else np.ones(values.shape, dtype=float)
    )
    valid = np.isfinite(values) & np.isfinite(weights)
    if not valid.any() or weights[valid].sum() == 0:
        return np.nan
    mean = np.average(values[valid], weights=weights[valid])
    return np.sqrt(np.average((values[valid] - mean) ** 2, weights=weights[valid]))


def daily_area_means(data):
    """Calculate an ocean-domain mean for every observed date."""
    rows = []
    for date, group in data.groupby("date", sort=True):
        rows.append({
            "raw_date": date,
            "mean": weighted_mean(group["value"], group["lat"]),
        })

    daily = pd.DataFrame(rows).dropna(subset=["mean"])
    daily["year"] = daily["raw_date"].dt.year
    daily["month"] = daily["raw_date"].dt.month
    daily["day"] = daily["raw_date"].dt.day
    return daily


def align_historical_dates(daily):
    """Move historical month/day values onto the 2026 plotting axis."""
    hist = daily[daily["year"].isin(HIST_YEARS)].copy()
    hist = hist[~((hist["month"] == 2) & (hist["day"] == 29))]
    hist["date"] = pd.to_datetime(
        {"year": 2026, "month": hist["month"], "day": hist["day"]},
        utc=True,
    )
    return hist[hist["date"].between(START, END)].copy()


def historical_climatology(hist):
    """Calculate the 2022-2025 daily mean and interannual standard deviation."""
    clim = (
        hist.groupby(["month", "day"], as_index=False)
        .agg(hist_mean=("mean", "mean"), hist_std=("mean", "std"))
        .fillna({"hist_std": 0.0})
    )
    clim["date"] = pd.to_datetime(
        {"year": 2026, "month": clim["month"], "day": clim["day"]},
        utc=True,
    )
    return clim[clim["date"].between(START, END)].copy()


def spatial_anomalies(data):
    """Compare each 2026 ocean grid to its 2022-2025 calendar-day grid."""
    started = perf_counter()
    hist = data[data["date"].dt.year.isin(HIST_YEARS)].copy()
    hist["month"] = hist["date"].dt.month
    hist["day"] = hist["date"].dt.day
    baseline = (
        hist.groupby(["month", "day", "lat", "lon"], as_index=False)["value"]
        .mean()
        .rename(columns={"value": "hist_value"})
    )

    current = data[
        (data["date"].dt.year == 2026) & data["date"].between(START, END)
    ].copy()
    rows = []
    dates = list(current.groupby("date", sort=True))
    print("[OMI SO2] Computing daily spatial anomalies...", flush=True)

    for index, (date, group) in enumerate(dates, start=1):
        base = baseline[
            (baseline["month"] == date.month) & (baseline["day"] == date.day)
        ]
        if base.empty:
            continue

        merged = group.merge(base[["lat", "lon", "hist_value"]], on=["lat", "lon"])
        if merged.empty:
            continue

        rows.append({
            "date": date,
            "diff_mean": (
                weighted_mean(group["value"], group["lat"])
                - weighted_mean(base["hist_value"], base["lat"])
            ),
            "diff_std": weighted_std(
                merged["value"] - merged["hist_value"], merged["lat"]
            ),
        })

        if index % 20 == 0 or index == len(dates):
            elapsed = perf_counter() - started
            rate = index / elapsed if elapsed else 0.0
            eta = (len(dates) - index) / rate if rate else 0.0
            print(
                f"[OMI SO2] Anomalies {index}/{len(dates)} "
                f"({100 * index / len(dates):5.1f}%) | "
                f"elapsed {elapsed_text(elapsed)} | ETA {elapsed_text(eta)}",
                flush=True,
            )

    return pd.DataFrame(rows)


def prepare():
    data = read_omi()
    cells = build_ocean_cells(data)
    data = data.merge(cells, on=["lat", "lon"], how="left")
    data = data[data["is_ocean"]].drop(columns="is_ocean")
    print(f"[OMI SO2] Retained {len(data):,} ocean cell-days", flush=True)

    daily = daily_area_means(data)
    df_2026 = daily[
        (daily["year"] == 2026) & daily["raw_date"].between(START, END)
    ].copy()
    df_2026["date"] = df_2026["raw_date"]

    df_line = (
        df_2026.set_index("date")
        .reindex(pd.date_range(START, END, freq="D", tz="UTC"))
        .rename_axis("date")
        .reset_index()
    )
    df_hist_yearly = align_historical_dates(daily)
    df_hist = historical_climatology(df_hist_yearly)
    df_diff = spatial_anomalies(data)
    return df_2026, df_line, df_hist_yearly, df_hist, df_diff


def save_csv(df):
    out = df.rename(columns={"mean": "OMI_SO2_ocean_area_mean_DU"})
    path = CSV_DIR / (
        f"OMI_SO2_2026_area_mean_timeseries_ocean_only_"
        f"{BBOX[0]}_{BBOX[1]}_{BBOX[2]}_{BBOX[3]}.csv"
    )
    out.to_csv(path, index=False)
    print(f"Saved CSV: {path}", flush=True)
    return path


# ============================================================
# Plotting
# ============================================================

def plot():
    started = perf_counter()
    df_2026, df_line, df_hist_yearly, df_hist, df_diff = prepare()
    csv_path = save_csv(df_2026)

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(17, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1.5]},
    )

    for label, start, end, color in PERIODS:
        start = pd.Timestamp(start, tz="UTC")
        end = pd.Timestamp(end, tz="UTC")
        ax1.axvspan(start, end + pd.Timedelta(days=1), color=color, alpha=0.45)
        ax1.text(
            start + (end - start) / 2,
            1.02,
            label,
            transform=ax1.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=12,
        )

    for color, (year, group) in zip(
        HIST_COLORS, df_hist_yearly.groupby("year", sort=True)
    ):
        ax1.plot(
            group["date"], group["mean"], color=color, lw=1.0, alpha=0.75,
            label=str(year),
        )

    ax1.fill_between(
        df_hist["date"],
        df_hist["hist_mean"] - df_hist["hist_std"],
        df_hist["hist_mean"] + df_hist["hist_std"],
        color="gray",
        alpha=0.18,
        lw=0,
    )
    ax1.plot(
        df_hist["date"],
        df_hist["hist_mean"],
        "o--",
        color="black",
        ms=3,
        lw=1.5,
        label="2022-2025 mean",
    )
    ax1.plot(df_line["date"], df_line["mean"], color="tab:red", lw=1.3)
    ax1.plot(
        df_2026["date"], df_2026["mean"], "o", color="tab:red", ms=3,
        label="2026",
    )

    ax1.set_ylabel(r"OMI SO$_2$ ocean mean [DU]")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)

    ax2.axhline(0, color="gray", lw=1)
    if not df_diff.empty:
        colors = np.where(df_diff["diff_mean"] >= 0, "tab:red", "tab:blue")
        ax2.bar(
            df_diff["date"],
            df_diff["diff_mean"],
            width=0.8,
            color=colors,
            edgecolor="black",
            linewidth=0.4,
        )
        ax2.errorbar(
            df_diff["date"],
            df_diff["diff_mean"],
            yerr=df_diff["diff_std"],
            fmt="none",
            ecolor="black",
            elinewidth=0.8,
            capsize=2,
        )
        ymax = np.nanmax(np.abs(df_diff["diff_mean"]) + df_diff["diff_std"])
        if np.isfinite(ymax) and ymax > 0:
            ax2.set_ylim(-1.15 * ymax, 1.15 * ymax)

    ax2.set_ylabel("Ocean anomaly [DU]")
    ax2.grid(alpha=0.3)

    for axis in (ax1, ax2):
        for date in ("2026-02-28", "2026-04-01"):
            axis.axvline(
                pd.Timestamp(date, tz="UTC"), color="gray", ls="--", lw=1.2
            )

    ax2.set_xlim(START - pd.Timedelta(days=2), END + pd.Timedelta(days=2))
    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax2.xaxis.set_minor_locator(mdates.DayLocator(interval=1))

    fig.suptitle(
        rf"OMI SO$_2$ ocean-only time series and anomaly "
        rf"({BBOX[2]}-{BBOX[3]}N, {BBOX[0]}-{BBOX[1]}E)",
        fontsize=16,
        y=0.93,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    figure_path = FIG_DIR / (
        f"OMI_SO2_2026_vs_2022_2025_timeseries_ocean_only_"
        f"{BBOX[0]}_{BBOX[1]}_{BBOX[2]}_{BBOX[3]}.png"
    )
    print("[OMI SO2] Rendering figure...", flush=True)
    fig.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(
        f"[OMI SO2] Saved figure: {figure_path} "
        f"(total {elapsed_text(perf_counter() - started)})",
        flush=True,
    )
    return figure_path, csv_path


if __name__ == "__main__":
    plot()
