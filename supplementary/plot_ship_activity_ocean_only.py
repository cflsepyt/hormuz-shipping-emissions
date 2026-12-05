"""Plot an ocean-only ship-activity time series in the OMI figure style.

Expected input files are named ``presence_daily_*.csv`` and contain at least
``lat``, ``lon``, ``date``, and ``vessel_count``.  By default, activity is the
daily sum of ``vessel_count`` over the ocean domain.  ``presence_hours`` can
be plotted instead with ``--metric presence_hours``.

Examples
--------
python plot_ship_activity_ocean_only.py --ship-dir "/path/to/ship_activity"
python plot_ship_activity_ocean_only.py --ship-dir "/path/to/ship_activity" \
    --metric presence_hours
"""

import argparse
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

# Set config.SHIP_DIR, or pass --ship-dir when running the script.
SHIP_DIR = config.SHIP_DIR
FIG_DIR = config.FIG_DIR
CSV_DIR = config.TABLE_DIR
MASK_DIR = config.MASK_DIR

BBOX = config.HORMUZ_BBOX  # lon_min, lon_max, lat_min, lat_max
HIST_YEARS = range(2022, 2026)
START = pd.Timestamp("2026-01-28", tz="UTC")
END = pd.Timestamp("2026-08-31", tz="UTC")

PERIODS = [
    ("Pre-event", "2026-01-28", "2026-02-27", "#DCF5F7"),
    ("Disruption", "2026-02-28", "2026-03-31", "#F9D5D3"),
    ("Recovery", "2026-04-01", "2026-08-31", "#D8EFD3"),
]
HIST_COLORS = ["#bdd7e7", "#6baed6", "#3182bd", "#08519c"]
OCEAN_MASK_CACHE = MASK_DIR / (
    f"ship_ocean_mask_{BBOX[0]}_{BBOX[1]}_{BBOX[2]}_{BBOX[3]}.csv"
)

FIG_DIR.mkdir(parents=True, exist_ok=True)
CSV_DIR.mkdir(parents=True, exist_ok=True)
MASK_DIR.mkdir(parents=True, exist_ok=True)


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


def read_ship_data(ship_dir, metric):
    """Read all ship files and aggregate flags within each cell/day."""
    files = sorted(ship_dir.glob("presence_daily_*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No presence_daily_*.csv files found in {ship_dir}. "
            "Set SHIP_DIR or pass --ship-dir."
        )

    required = {"lat", "lon", "date", metric}
    frames = []
    started = perf_counter()
    print(f"[ships] Reading {len(files)} files from {ship_dir}...", flush=True)

    for path in files:
        columns = set(pd.read_csv(path, nrows=0).columns)
        missing = required.difference(columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frames.append(pd.read_csv(path, usecols=list(required)))

    data = pd.concat(frames, ignore_index=True)
    data["date"] = pd.to_datetime(data["date"], utc=True, errors="coerce")
    data[metric] = pd.to_numeric(data[metric], errors="coerce")

    lon_min, lon_max, lat_min, lat_max = BBOX
    data = data[
        data["lon"].between(lon_min, lon_max)
        & data["lat"].between(lat_min, lat_max)
        & data["date"].notna()
        & data[metric].notna()
        & (data[metric] >= 0)
    ]

    # Rows are split by vessel flag. Sum all flags in a cell before summing
    # the full ocean domain, so each cell/day appears only once downstream.
    data = (
        data.groupby(["date", "lat", "lon"], as_index=False, sort=False)[metric]
        .sum()
    )
    if data.empty:
        raise ValueError("No valid ship-activity rows remain after filtering")

    print(
        f"[ships] Loaded {len(data):,} cell-days spanning "
        f"{data['date'].min().date()} to {data['date'].max().date()} in "
        f"{elapsed_text(perf_counter() - started)}",
        flush=True,
    )
    return data


def ocean_cells(data):
    """Classify unique ship-grid centers as ocean or land."""
    cells = (
        data[["lat", "lon"]]
        .drop_duplicates()
        .sort_values(["lat", "lon"])
        .reset_index(drop=True)
    )

    if OCEAN_MASK_CACHE.exists():
        cached = pd.read_csv(OCEAN_MASK_CACHE)
        columns = ["lat", "lon", "is_ocean"]
        if set(columns).issubset(cached.columns):
            candidate = cells.merge(cached[columns], on=["lat", "lon"], how="left")
            if candidate["is_ocean"].notna().all():
                candidate["is_ocean"] = candidate["is_ocean"].astype(bool)
                print(f"[mask] Loaded ship ocean mask: {OCEAN_MASK_CACHE}", flush=True)
                return candidate
        print(f"[mask] Ignoring incomplete cache: {OCEAN_MASK_CACHE}", flush=True)

    started = perf_counter()
    print("[mask] Building 10 m-resolution ship ocean mask...", flush=True)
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

    cells["is_ocean"] = ~is_land
    cells.to_csv(OCEAN_MASK_CACHE, index=False)
    print(
        f"[mask] Found {cells['is_ocean'].sum():,} ocean cells out of "
        f"{len(cells):,} cells in {elapsed_text(perf_counter() - started)}; "
        f"cached at {OCEAN_MASK_CACHE}",
        flush=True,
    )
    return cells


def daily_ocean_totals(data, metric):
    """Sum ship activity over all ocean cells for each date."""
    cells = ocean_cells(data)
    ocean = data.merge(cells, on=["lat", "lon"], how="left")
    ocean = ocean[ocean["is_ocean"]]
    if ocean.empty:
        raise ValueError("No ocean ship cells remain after applying the land mask")

    daily = (
        ocean.groupby("date", as_index=False)[metric]
        .sum()
        .rename(columns={metric: "activity"})
        .sort_values("date")
    )
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    daily["day"] = daily["date"].dt.day
    print(
        f"[ships] Retained {len(ocean):,} ocean cell-days and "
        f"{len(daily):,} daily totals",
        flush=True,
    )
    return daily


def prepare(data, metric):
    """Prepare 2026, historical, climatology, and anomaly tables."""
    daily = daily_ocean_totals(data, metric)

    current = daily[
        (daily["year"] == 2026) & daily["date"].between(START, END)
    ].copy()
    current_line = (
        current.set_index("date")
        .reindex(pd.date_range(START, END, freq="D", tz="UTC"))
        .rename_axis("date")
        .reset_index()
    )

    historical = daily[daily["year"].isin(HIST_YEARS)].copy()
    historical = historical[
        ~((historical["month"] == 2) & (historical["day"] == 29))
    ]
    if historical.empty:
        historical["plot_date"] = pd.Series(dtype="datetime64[ns, UTC]")
        climatology = pd.DataFrame(
            columns=["month", "day", "hist_mean", "hist_std", "date"]
        )
    else:
        historical["plot_date"] = pd.to_datetime(
            {
                "year": 2026,
                "month": historical["month"],
                "day": historical["day"],
            },
            utc=True,
        )
        historical = historical[historical["plot_date"].between(START, END)]
        climatology = (
            historical.groupby(["month", "day"], as_index=False)
            .agg(hist_mean=("activity", "mean"), hist_std=("activity", "std"))
            .fillna({"hist_std": 0.0})
        )
        climatology["date"] = pd.to_datetime(
            {
                "year": 2026,
                "month": climatology["month"],
                "day": climatology["day"],
            },
            utc=True,
        )

    anomaly = current.merge(
        climatology[["month", "day", "hist_mean", "hist_std"]],
        on=["month", "day"],
        how="inner",
    )
    anomaly["difference"] = anomaly["activity"] - anomaly["hist_mean"]
    return current, current_line, historical, climatology, anomaly


def metric_labels(metric):
    """Return human-readable labels and a filename token for a metric."""
    if metric == "presence_hours":
        return (
            "Ocean-domain daily presence [hours]",
            "Presence-hour anomaly [hours]",
            "presence_hours",
        )
    return (
        "Ocean-domain daily vessel count",
        "Daily vessel-count anomaly",
        "vessel_count",
    )


def save_csv(current, metric_token):
    """Save the valid 2026 ocean-domain daily totals."""
    output = current.rename(columns={"activity": metric_token})
    path = CSV_DIR / (
        f"ship_activity_2026_{metric_token}_ocean_only_"
        f"{BBOX[0]}_{BBOX[1]}_{BBOX[2]}_{BBOX[3]}.csv"
    )
    output.to_csv(path, index=False)
    print(f"Saved CSV: {path}", flush=True)
    return path


# ============================================================
# Plotting
# ============================================================

def plot(ship_dir, metric):
    started = perf_counter()
    data = read_ship_data(ship_dir, metric)
    current, current_line, historical, climatology, anomaly = prepare(data, metric)
    ylabel, anomaly_ylabel, metric_token = metric_labels(metric)
    csv_path = save_csv(current, metric_token)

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
        HIST_COLORS, historical.groupby("year", sort=True)
    ):
        ax1.plot(
            group["plot_date"],
            group["activity"],
            color=color,
            lw=1.0,
            alpha=0.75,
            label=str(year),
        )

    if not climatology.empty:
        ax1.fill_between(
            climatology["date"],
            climatology["hist_mean"] - climatology["hist_std"],
            climatology["hist_mean"] + climatology["hist_std"],
            color="gray",
            alpha=0.18,
            lw=0,
        )
        ax1.plot(
            climatology["date"],
            climatology["hist_mean"],
            "o--",
            color="black",
            ms=3,
            lw=1.5,
            label="2022-2025 mean",
        )

    ax1.plot(
        current_line["date"], current_line["activity"], color="tab:red", lw=1.3
    )
    ax1.plot(
        current["date"],
        current["activity"],
        "o",
        color="tab:red",
        ms=3,
        label="2026",
    )
    ax1.set_ylabel(ylabel)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)

    ax2.axhline(0, color="gray", lw=1)
    if not anomaly.empty:
        colors = np.where(anomaly["difference"] >= 0, "tab:red", "tab:blue")
        ax2.bar(
            anomaly["date"],
            anomaly["difference"],
            width=0.8,
            color=colors,
            edgecolor="black",
            linewidth=0.4,
        )
        ax2.errorbar(
            anomaly["date"],
            anomaly["difference"],
            yerr=anomaly["hist_std"],
            fmt="none",
            ecolor="black",
            elinewidth=0.8,
            capsize=2,
        )
        ymax = np.nanmax(np.abs(anomaly["difference"]) + anomaly["hist_std"])
        if np.isfinite(ymax) and ymax > 0:
            ax2.set_ylim(-1.15 * ymax, 1.15 * ymax)
    else:
        ax2.text(
            0.5,
            0.5,
            "Historical data are required to calculate anomalies",
            transform=ax2.transAxes,
            ha="center",
            va="center",
            color="0.35",
        )

    ax2.set_ylabel(anomaly_ylabel)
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
        rf"Ship activity ocean-only time series and anomaly "
        rf"({BBOX[2]}-{BBOX[3]}N, {BBOX[0]}-{BBOX[1]}E)",
        fontsize=16,
        y=0.93,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    figure_path = FIG_DIR / (
        f"ship_activity_2026_vs_2022_2025_{metric_token}_ocean_only_"
        f"{BBOX[0]}_{BBOX[1]}_{BBOX[2]}_{BBOX[3]}.png"
    )
    fig.savefig(figure_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(
        f"Saved figure: {figure_path} "
        f"(total {elapsed_text(perf_counter() - started)})",
        flush=True,
    )
    return figure_path, csv_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot ocean-only ship activity in the OMI time-series style."
    )
    parser.add_argument(
        "--ship-dir",
        type=Path,
        default=SHIP_DIR,
        help=f"Folder containing presence_daily_*.csv (default: {SHIP_DIR})",
    )
    parser.add_argument(
        "--metric",
        choices=("vessel_count", "presence_hours"),
        default="vessel_count",
        help="Ship-activity field to sum (default: vessel_count)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    plot(arguments.ship_dir.resolve(), arguments.metric)
