"""Plot monthly ocean-only OMI SO2 spatial-anomaly maps.

For every 2026 day, the OMI grid is compared with the mean grid for the
same calendar day in 2022-2025.  Daily anomaly grids are then averaged by
month, matching the method and figure style in ``plot_no2_so2_anom_map.py``.
OMI SO2 values are plotted in Dobson units (DU).

Each panel title gives the area-weighted ocean mean of the plotted monthly
anomaly map, with a 95% CI that accounts for correlation between consecutive
days (see ``anomaly_uncertainty.py``).
"""

from pathlib import Path

import matplotlib

# This batch script writes a PNG and does not require a display server.
matplotlib.use("Agg")

import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.prepared import prep

import anomaly_uncertainty as au

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


# ============================================================
# Settings
# ============================================================

OMI_DIR = config.OMI_DIR
FIG_DIR = config.FIG_DIR

BBOX = config.HORMUZ_BBOX  # lon_min, lon_max, lat_min, lat_max
HIST_YEARS = [2022, 2023, 2024, 2025]
MONTHS = [1, 2, 3, 4, 5, 6, 7, 8]
VALID_MIN = -5.0
USE_AREA_WEIGHT = True

OCEAN_MASK_CACHE = config.MASK_DIR / (
    f"omi_ocean_mask_{BBOX[0]}_{BBOX[1]}_{BBOX[2]}_{BBOX[3]}.csv"
)

FIG_DIR.mkdir(parents=True, exist_ok=True)
config.MASK_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Data and mask helpers
# ============================================================

def read_omi():
    """Read OMI CSVs and return one valid value per date/grid cell."""
    files = sorted(OMI_DIR.glob("so2_*.csv"))
    if not files:
        raise FileNotFoundError(f"No so2_*.csv files found in {OMI_DIR}")

    print(f"Reading {len(files)} OMI SO2 files from {OMI_DIR}...", flush=True)
    required = {"lat", "lon", "value", "date"}
    frames = []
    for path in files:
        frame = pd.read_csv(path, usecols=lambda column: column in required)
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
    ]

    # Avoid giving repeated observations of a cell/day extra weight.
    return (
        data.groupby(["date", "lat", "lon"], as_index=False, sort=False)["value"]
        .mean()
    )


def ocean_cells(data):
    """Classify unique cell centers as ocean or land using Natural Earth."""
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
                print(f"Loaded ocean mask: {OCEAN_MASK_CACHE}", flush=True)
                return candidate

        print(f"Ignoring incomplete ocean-mask cache: {OCEAN_MASK_CACHE}", flush=True)

    print("Building 10 m-resolution ocean mask...", flush=True)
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
    print(f"Saved ocean mask: {OCEAN_MASK_CACHE}", flush=True)
    return cells


# ============================================================
# Anomaly calculation
# ============================================================

def monthly_daily_anomaly(data, month):
    """Average daily 2026-minus-2022-2025 anomaly grids for one month.

    Returns ``(monthly_table, daily_stack, weights)``, or ``None`` if there
    is no data.  ``daily_stack`` has shape (days_in_month, cells) and holds
    each calendar day's anomaly at the cells of ``monthly_table``, with NaN
    where a cell was not observed.  ``weights`` are those cells' area weights.
    """
    hist = data[data["date"].dt.year.isin(HIST_YEARS)].copy()
    hist["month"] = hist["date"].dt.month
    hist["day"] = hist["date"].dt.day
    hist = hist[hist["month"] == month]

    baseline = (
        hist.groupby(["day", "lat", "lon"], as_index=False)["value"]
        .mean()
        .rename(columns={"value": "hist_value"})
    )

    current = data[
        (data["date"].dt.year == 2026) & (data["date"].dt.month == month)
    ]
    daily_diffs = []

    for date, current_day in current.groupby("date", sort=True):
        historical_day = baseline[baseline["day"] == date.day]
        if historical_day.empty:
            continue

        diff = current_day.merge(
            historical_day[["lat", "lon", "hist_value"]],
            on=["lat", "lon"],
            how="inner",
        )
        if diff.empty:
            continue

        diff["anomaly"] = diff["value"] - diff["hist_value"]
        diff["day"] = date.day
        daily_diffs.append(diff[["day", "lat", "lon", "anomaly"]])

    if not daily_diffs:
        return None

    combined = pd.concat(daily_diffs, ignore_index=True)
    monthly = combined.groupby(["lat", "lon"], as_index=False)["anomaly"].mean()

    cell = pd.MultiIndex.from_frame(monthly[["lat", "lon"]]).get_indexer(
        pd.MultiIndex.from_frame(combined[["lat", "lon"]])
    )
    days = pd.Period(f"2026-{month:02d}").days_in_month
    stack = np.full((days, len(monthly)), np.nan)
    stack[combined["day"].to_numpy() - 1, cell] = combined["anomaly"].to_numpy()
    weights = au.latitude_weights(monthly["lat"], USE_AREA_WEIGHT)
    return monthly, stack, weights


def to_grid(anomaly, latitudes, longitudes):
    """Place a long-form anomaly table onto the complete OMI grid."""
    return (
        anomaly.pivot(index="lat", columns="lon", values="anomaly")
        .reindex(index=latitudes, columns=longitudes)
        .to_numpy()
    )


# ============================================================
# Plot
# ============================================================

def plot_monthly_maps():
    data = read_omi()
    cells = ocean_cells(data)
    data = data.merge(cells, on=["lat", "lon"], how="left")
    data = data[data["is_ocean"]].drop(columns="is_ocean")
    print(f"Retained {len(data):,} ocean cell-days", flush=True)

    latitudes = np.sort(cells["lat"].unique())
    longitudes = np.sort(cells["lon"].unique())
    results = [monthly_daily_anomaly(data, month) for month in MONTHS]
    anomalies = [None if result is None else result[0] for result in results]
    valid = [anomaly for anomaly in anomalies if anomaly is not None]
    if not valid:
        raise ValueError("No valid monthly OMI SO2 anomalies were found")

    uncertainty = au.monthly_uncertainty(
        {
            month: (result[1], result[2])
            for month, result in zip(MONTHS, results)
            if result is not None
        },
        label="OMI SO2 [DU]",
    )
    # Two significant figures in the uncertainty (3 decimals for these values).
    decimals = au.ci_decimals(
        [summary["half_width"] for summary in uncertainty.values()],
        significant=2,
    )

    grids = [
        None if anomaly is None else to_grid(anomaly, latitudes, longitudes)
        for anomaly in anomalies
    ]
    finite_values = np.concatenate([
        grid[np.isfinite(grid)] for grid in grids if grid is not None
    ])
    if finite_values.size == 0:
        raise ValueError("The monthly OMI SO2 anomaly grids contain no finite values")

    vmax = np.percentile(np.abs(finite_values), 98)
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0

    projection = ccrs.PlateCarree()
    xticks = np.arange(47.5, 63.0, 2.5)
    yticks = np.arange(23, 30, 1)
    ncols = 4
    nrows = int(np.ceil(len(MONTHS) / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(18.0, 7.6),
        subplot_kw={"projection": projection},
    )
    axes = np.asarray(axes).ravel()
    fig.subplots_adjust(
        left=0.06,
        right=0.90,
        bottom=0.08,
        top=0.86,
        wspace=0.20,
        hspace=0.03,
    )

    image = None
    for axis in axes:
        axis.set_visible(False)

    for index, (month, anomaly, grid) in enumerate(zip(MONTHS, anomalies, grids)):
        if anomaly is None:
            continue

        axis = axes[index]
        axis.set_visible(True)
        image = axis.pcolormesh(
            longitudes,
            latitudes,
            grid,
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            shading="auto",
            transform=projection,
        )
        axis.set_extent(BBOX, crs=projection)
        axis.coastlines(resolution="10m", linewidth=0.8)
        axis.gridlines(
            draw_labels=False, linewidth=0.3, color="0.75", alpha=0.5
        )
        axis.set_xticks(xticks, crs=projection)
        axis.set_yticks(yticks, crs=projection)
        axis.xaxis.set_major_formatter(LongitudeFormatter(degree_symbol="°"))
        axis.yaxis.set_major_formatter(LatitudeFormatter(degree_symbol="°"))
        axis.tick_params(labelsize=10)

        summary = uncertainty[month]
        month_name = pd.Timestamp(2026, month, 1).strftime("%B")
        axis.set_title(
            f"{month_name}: 2026 − 2022–2025 mean\n"
            f"(ocean mean: "
            f"{au.format_mean_ci(summary['mean'], summary['half_width'], decimals)}, "
            f"{au.CONFIDENCE:.0%} CI)",
            fontsize=11,
            pad=6,
        )

    color_axis = fig.add_axes([0.92, 0.18, 0.014, 0.56])
    colorbar = fig.colorbar(image, cax=color_axis, orientation="vertical")
    colorbar.ax.tick_params(labelsize=10)
    colorbar.set_label(r"OMI SO$_2$ anomaly [DU]", fontsize=11)

    fig.suptitle(
        rf"OMI SO$_2$ ocean-only spatial anomaly" "\n"
        rf"2026 vs 2022-2025 mean "
        rf"({BBOX[2]}-{BBOX[3]}°N, {BBOX[0]}-{BBOX[1]}°E)",
        fontsize=18,
        y=0.94,
    )

    output = FIG_DIR / (
        f"OMI_SO2_ocean_only_monthly_spatial_anomaly_2026_vs_2022_2025_"
        f"{BBOX[0]}_{BBOX[1]}_{BBOX[2]}_{BBOX[3]}.png"
    )
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}", flush=True)
    return output


if __name__ == "__main__":
    plot_monthly_maps()
