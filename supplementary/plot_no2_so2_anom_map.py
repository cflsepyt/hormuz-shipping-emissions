"""Plot ocean-only TROPOMI NO2 and SO2 monthly spatial anomalies.

Each panel title gives the area-weighted ocean mean of the plotted monthly
anomaly map, with a 95% CI that accounts for correlation between consecutive
days (see ``anomaly_uncertainty.py``).
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import xarray as xr

# This batch script writes PNG files and does not need a display server.
matplotlib.use("Agg")

import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
import matplotlib.pyplot as plt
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

BBOX = config.HORMUZ_BBOX
NC_DIR = config.STACK_DIR
FIG_DIR = config.FIG_DIR
PRODUCTS = ["NO2", "SO2"]
HIST_YEARS = [2022, 2023, 2024, 2025]
MONTHS = [1, 2, 3, 4, 5, 6, 7, 8]
SCALE = 6.022e19 / 1e16
OCEAN_ONLY = True

LABELS = {"NO2": r"NO$_2$", "SO2": r"SO$_2$"}
OCEAN_MASK_CACHE = config.MASK_DIR / (
    f"ocean_mask_{BBOX[0]}_{BBOX[1]}_{BBOX[2]}_{BBOX[3]}.nc"
)

FIG_DIR.mkdir(parents=True, exist_ok=True)
config.MASK_DIR.mkdir(parents=True, exist_ok=True)
_ocean_mask = None


# ============================================================
# Helpers
# ============================================================

def read_daily(var):
    """Read a TROPOMI stack and aggregate multiple overpasses by day."""
    path = NC_DIR / (
        f"{var}_gridded_stack_{BBOX[0]}_{BBOX[1]}_{BBOX[2]}_{BBOX[3]}.nc"
    )
    with xr.open_dataset(path) as dataset:
        source = (
            dataset["column"]
            if "column" in dataset.data_vars
            else dataset[list(dataset.data_vars)[0]]
        )
        source["time"] = pd.to_datetime(source["time"].values, utc=True)
        dates = pd.to_datetime(source["time"].values, utc=True).date
        daily = (
            source.assign_coords(date=("time", pd.to_datetime(dates)))
            .groupby("date")
            .mean("time", skipna=True)
            .load()
        )
    return daily


def ocean_mask(da):
    """Return a boolean ocean mask on the input grid, using a local cache."""
    global _ocean_mask

    if _ocean_mask is not None:
        same_grid = (
            _ocean_mask.sizes.get("lat") == da.sizes.get("lat")
            and _ocean_mask.sizes.get("lon") == da.sizes.get("lon")
            and np.allclose(_ocean_mask.lat.values, da.lat.values)
            and np.allclose(_ocean_mask.lon.values, da.lon.values)
        )
        if same_grid:
            return _ocean_mask
        _ocean_mask = None

    if OCEAN_MASK_CACHE.exists():
        with xr.open_dataarray(OCEAN_MASK_CACHE) as cached:
            candidate = cached.load().astype(bool)

        same_grid = (
            candidate.sizes.get("lat") == da.sizes.get("lat")
            and candidate.sizes.get("lon") == da.sizes.get("lon")
            and np.allclose(candidate.lat.values, da.lat.values)
            and np.allclose(candidate.lon.values, da.lon.values)
        )
        if same_grid:
            _ocean_mask = candidate
            print(f"Loaded ocean mask: {OCEAN_MASK_CACHE}", flush=True)
            return _ocean_mask
        print(f"Ignoring {OCEAN_MASK_CACHE}: its grid does not match", flush=True)

    print("Building 10 m-resolution ocean mask...", flush=True)
    try:
        land_path = shpreader.natural_earth("10m", "physical", "land")
    except Exception as exc:
        raise RuntimeError(
            "Cartopy could not obtain its Natural Earth 10 m land data, and "
            f"no compatible cached mask was found at {OCEAN_MASK_CACHE}."
        ) from exc

    land_geometry = unary_union(list(shpreader.Reader(land_path).geometries()))
    lon2d, lat2d = np.meshgrid(da.lon.values, da.lat.values)

    if hasattr(shapely, "contains_xy"):
        shapely.prepare(land_geometry)
        is_land = shapely.contains_xy(land_geometry, lon2d, lat2d)
    else:
        land = prep(land_geometry)
        is_land = np.array([
            land.contains(Point(lon, lat))
            for lon, lat in zip(lon2d.ravel(), lat2d.ravel())
        ]).reshape(lon2d.shape)

    _ocean_mask = xr.DataArray(
        ~is_land,
        dims=("lat", "lon"),
        coords={"lat": da.lat, "lon": da.lon},
        name="ocean_mask",
    )
    _ocean_mask.astype("uint8").to_netcdf(OCEAN_MASK_CACHE)
    print(f"Saved ocean mask: {OCEAN_MASK_CACHE}", flush=True)
    return _ocean_mask


def mask_ocean(da):
    """Mask land cells when ocean-only processing is enabled."""
    return da.where(ocean_mask(da)) if OCEAN_ONLY else da


def monthly_daily_anom(da, month):
    """Average daily 2026-minus-historical anomaly grids for one month.

    Returns ``(monthly_grid, daily_stack)`` in plotting units, or ``None``
    if there is no data.  ``daily_stack`` has shape (days_in_month,
    lat * lon) and holds each calendar day's anomaly map, with NaN rows on
    missing days.
    """
    all_dates = pd.to_datetime(da["date"].values)
    days_in_month = pd.Period(f"2026-{month:02d}").days_in_month
    n_pixels = da.sizes["lat"] * da.sizes["lon"]
    differences = []
    daily_maps = {}

    dates = pd.date_range(
        f"2026-{month:02d}-01",
        f"2026-{month:02d}-{days_in_month}",
        freq="D",
    )
    for date in dates:
        if date not in all_dates:
            continue

        map_2026 = da.sel(date=date)
        historical = da.sel(
            date=(
                da["date"].dt.year.isin(HIST_YEARS)
                & (da["date"].dt.month == date.month)
                & (da["date"].dt.day == date.day)
            )
        )
        if historical.sizes.get("date", 0) == 0:
            continue

        difference = map_2026 - historical.mean("date", skipna=True)
        differences.append(difference)
        daily_maps[date] = SCALE * difference.transpose("lat", "lon").values.ravel()

    if not differences:
        return None

    monthly = (
        xr.concat(differences, dim="date").mean("date", skipna=True) * SCALE
    ).transpose("lat", "lon")
    return monthly, au.calendar_stack(daily_maps, 2026, month, n_pixels)


# ============================================================
# Plot
# ============================================================

def plot_monthly_maps(var):
    daily = mask_ocean(read_daily(var))
    results = [monthly_daily_anom(daily, month) for month in MONTHS]
    differences = [None if result is None else result[0] for result in results]
    valid = [difference for difference in differences if difference is not None]
    if not valid:
        print(f"No valid monthly anomaly for {var}")
        return None

    lat2d, _ = np.meshgrid(daily["lat"].values, daily["lon"].values, indexing="ij")
    weights = au.latitude_weights(lat2d.ravel())
    uncertainty = au.monthly_uncertainty(
        {
            month: (result[1], weights)
            for month, result in zip(MONTHS, results)
            if result is not None
        },
        label=f"TROPOMI {var} [1e16 molec cm-2]",
    )
    decimals = au.ci_decimals(
        [summary["half_width"] for summary in uncertainty.values()]
    )

    all_values = np.concatenate([difference.values.ravel() for difference in valid])
    finite_values = all_values[np.isfinite(all_values)]
    if finite_values.size == 0:
        print(f"No finite monthly anomaly values for {var}")
        return None

    vmax = np.percentile(np.abs(finite_values), 98)
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0

    name = LABELS.get(var, var)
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

    for index, (month, difference) in enumerate(zip(MONTHS, differences)):
        if difference is None:
            continue

        axis = axes[index]
        axis.set_visible(True)
        image = axis.pcolormesh(
            daily["lon"],
            daily["lat"],
            difference.values,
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
    colorbar.set_label(
        rf"{name} anomaly [$\times 10^{{16}}$ molec cm$^{{-2}}$]",
        fontsize=11,
    )

    fig.suptitle(
        rf"TROPOMI {name} ocean-only spatial anomaly" "\n"
        rf"2026 vs 2022-2025 mean "
        rf"({BBOX[2]}-{BBOX[3]}°N, {BBOX[0]}-{BBOX[1]}°E)",
        fontsize=18,
        y=0.94,
    )

    output = FIG_DIR / (
        f"{var}_monthly_spatial_anomaly_2026_vs_2022_2025_ocean_only_"
        f"{BBOX[0]}_{BBOX[1]}_{BBOX[2]}_{BBOX[3]}.png"
    )
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}", flush=True)
    return output


if __name__ == "__main__":
    for product in PRODUCTS:
        plot_monthly_maps(product)
