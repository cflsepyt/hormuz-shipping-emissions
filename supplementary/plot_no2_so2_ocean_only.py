import os
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib

# This is a batch plotting script; it must not require Qt/X11 under WSL.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import cartopy.io.shapereader as shpreader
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

BBOX = config.HORMUZ_BBOX
NC_DIR = str(config.STACK_DIR)
FIG_DIR = str(config.FIG_DIR)
CSV_DIR = str(config.TABLE_DIR)

PRODUCTS = ["NO2", "SO2"]
HIST_YEARS = range(2022, 2026)

START = pd.Timestamp("2026-01-28", tz="UTC")
END = pd.Timestamp("2026-08-31", tz="UTC")

USE_AREA_WEIGHT = True
OCEAN_ONLY = True
SCALE = 6.022e19 / 1e16

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)
config.MASK_DIR.mkdir(parents=True, exist_ok=True)

PERIODS = [
    ("Pre-event",  "2026-01-28", "2026-02-27", "#DCF5F7"),
    ("Disruption", "2026-02-28", "2026-03-31", "#F9D5D3"),
    ("Recovery",  "2026-04-01", "2026-08-31", "#D8EFD3"),
]

LABELS = {"NO2": r"NO$_2$", "SO2": r"SO$_2$"}
HIST_COLORS = ["#bdd7e7", "#6baed6", "#3182bd", "#08519c"]

_ocean_mask = None
OCEAN_MASK_CACHE = config.MASK_DIR / (
    f"ocean_mask_{BBOX[0]}_{BBOX[1]}_{BBOX[2]}_{BBOX[3]}.nc"
)


# ============================================================
# Functions
# ============================================================

def elapsed_text(seconds):
    """Format a duration for concise progress messages."""
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}h {minutes:02d}m {seconds:02d}s" if hours else f"{minutes:d}m {seconds:02d}s"


def read_daily(var):
    path = f"{NC_DIR}/{var}_gridded_stack_{BBOX[0]}_{BBOX[1]}_{BBOX[2]}_{BBOX[3]}.nc"
    started = perf_counter()
    print(f"[{var}] Reading and aggregating daily grids from {path}...", flush=True)

    with xr.open_dataset(path) as ds:
        da = ds["column"] if "column" in ds.data_vars else ds[list(ds.data_vars)[0]]

        da["time"] = pd.to_datetime(da["time"].values, utc=True)
        dates = pd.to_datetime(da["time"].values, utc=True).date

        # Load while the file is open.  Later anomaly calculations reuse this
        # daily array many times, so they should not repeatedly access NetCDF.
        daily = (
            da.assign_coords(date=("time", pd.to_datetime(dates)))
            .groupby("date")
            .mean("time", skipna=True)
            .load()
        )

    print(
        f"[{var}] Daily grids ready: {daily.sizes['date']:,} days "
        f"in {elapsed_text(perf_counter() - started)}",
        flush=True,
    )
    return daily


def ocean_mask(da):
    global _ocean_mask
    if _ocean_mask is not None:
        return _ocean_mask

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
            print(
                f"[mask] Loaded project ocean mask: {OCEAN_MASK_CACHE}",
                flush=True,
            )
            return _ocean_mask

        print(
            f"[mask] Ignoring {OCEAN_MASK_CACHE}: its grid does not match.",
            flush=True,
        )

    started = perf_counter()
    print("[mask] Building 10 m-resolution ocean mask...", flush=True)
    try:
        shp = shpreader.natural_earth("10m", "physical", "land")
    except Exception as exc:
        raise RuntimeError(
            f"No compatible cached ocean mask was found at "
            f"{OCEAN_MASK_CACHE}, and Cartopy could not obtain its Natural "
            "Earth land data. Generate the cache once on a machine where "
            "Cartopy already has the 10 m land dataset, then rerun in WSL."
        ) from exc
    land_geometry = unary_union(list(shpreader.Reader(shp).geometries()))

    lon2d, lat2d = np.meshgrid(da.lon.values, da.lat.values)

    if hasattr(shapely, "contains_xy"):
        # Shapely 2 performs all point tests in compiled, vectorized code.
        # Preparing the complex 10 m land geometry is essential; without its
        # spatial index, vectorized containment can take several minutes.
        shapely.prepare(land_geometry)
        is_land = shapely.contains_xy(land_geometry, lon2d, lat2d)
    else:
        land = prep(land_geometry)
        is_land = np.array([
            land.contains(Point(x, y))
            for x, y in zip(lon2d.ravel(), lat2d.ravel())
        ]).reshape(lon2d.shape)

    _ocean_mask = xr.DataArray(
        ~is_land,
        dims=("lat", "lon"),
        coords={"lat": da.lat, "lon": da.lon},
        name="ocean_mask",
    )

    # NetCDF has no portable boolean type, so store 0/1 and restore boolean
    # when loading.  Keeping this cache in the project makes it available to
    # both Windows and WSL and removes Cartopy's runtime network dependency.
    _ocean_mask.astype("uint8").to_netcdf(OCEAN_MASK_CACHE)

    print(
        f"[mask] Ocean mask ready for {is_land.size:,} cells "
        f"in {elapsed_text(perf_counter() - started)}; cached at "
        f"{OCEAN_MASK_CACHE}",
        flush=True,
    )
    return _ocean_mask


def mask_ocean(da):
    return da.where(ocean_mask(da)) if OCEAN_ONLY else da


def area_mean(da):
    da = mask_ocean(da)

    if not USE_AREA_WEIGHT:
        return da.mean(("lat", "lon"), skipna=True)

    w = np.cos(np.deg2rad(da.lat))
    return da.weighted(w).mean(("lat", "lon"), skipna=True)


def area_std(da):
    da = mask_ocean(da)

    if not USE_AREA_WEIGHT:
        return da.std(("lat", "lon"), skipna=True)

    w = np.cos(np.deg2rad(da.lat))
    m = da.weighted(w).mean(("lat", "lon"), skipna=True)

    return np.sqrt(((da - m) ** 2).weighted(w).mean(("lat", "lon"), skipna=True))


def ts_df(da, date_as_2026=False):
    ts = area_mean(da)

    df = pd.DataFrame({
        "raw_date": pd.to_datetime(ts.date.values, utc=True),
        "mean": ts.values,
    }).dropna()

    df["year"] = df.raw_date.dt.year
    df["month"] = df.raw_date.dt.month
    df["day"] = df.raw_date.dt.day

    df = df[~((df.month == 2) & (df.day == 29))].copy()

    if date_as_2026:
        df["date"] = pd.to_datetime(
            {"year": 2026, "month": df.month, "day": df.day},
            utc=True,
        )
    else:
        df["date"] = df["raw_date"]

    df = df[(df.date >= START) & (df.date <= END)].copy()
    df["mean_scaled"] = df["mean"] * SCALE

    return df


def clim_df(df):
    clim = (
        df.groupby(["month", "day"], as_index=False)
        .agg(hist_mean=("mean", "mean"), hist_std=("mean", "std"))
        .fillna(0)
    )

    clim["date"] = pd.to_datetime(
        {"year": 2026, "month": clim.month, "day": clim.day},
        utc=True,
    )

    clim = clim[(clim.date >= START) & (clim.date <= END)].copy()
    clim["hist_mean_scaled"] = clim.hist_mean * SCALE
    clim["hist_std_scaled"] = clim.hist_std * SCALE

    return clim


def anomaly_df(da_2026, da_hist, var="product", progress_interval=20):
    rows = []
    valid_dates = set(pd.to_datetime(da_2026.date.values))
    dates = pd.date_range(START.tz_convert(None), END.tz_convert(None), freq="D")
    started = perf_counter()
    print(f"[{var}] Computing daily spatial anomalies...", flush=True)

    for day_number, date in enumerate(dates, start=1):
        if date not in valid_dates:
            pass
        else:
            hist = da_hist.sel(
                date=(da_hist.date.dt.month == date.month)
                & (da_hist.date.dt.day == date.day)
            )

            if hist.sizes.get("date", 0) != 0:
                m2026 = da_2026.sel(date=date)
                mhist = hist.mean("date", skipna=True)
                diff = m2026 - mhist

                rows.append({
                    "date": pd.Timestamp(date, tz="UTC"),
                    "diff_mean": area_mean(m2026).item() - area_mean(mhist).item(),
                    "diff_std": area_std(diff).item(),
                })

        if progress_interval and (
            day_number % progress_interval == 0 or day_number == len(dates)
        ):
            elapsed = perf_counter() - started
            rate = day_number / elapsed if elapsed else 0.0
            eta = (len(dates) - day_number) / rate if rate else 0.0
            print(
                f"[{var}] Anomalies {day_number}/{len(dates)} "
                f"({100 * day_number / len(dates):5.1f}%) | "
                f"elapsed {elapsed_text(elapsed)} | ETA {elapsed_text(eta)}",
                flush=True,
            )

    df = pd.DataFrame(rows)

    if len(df):
        df["diff_mean_scaled"] = df.diff_mean * SCALE
        df["diff_std_scaled"] = df.diff_std * SCALE

    return df


def prepare(var):
    started = perf_counter()
    da = read_daily(var)

    da_2026 = da.sel(date=da.date.dt.year == 2026)
    da_hist = da.sel(date=da.date.dt.year.isin(list(HIST_YEARS)))

    df_2026 = ts_df(da_2026)

    df_line = (
        df_2026.set_index("date")
        .reindex(pd.date_range(START, END, freq="D", tz="UTC"))
        .rename_axis("date")
        .reset_index()
    )

    df_hist_yearly = ts_df(da_hist, date_as_2026=True)
    df_hist = clim_df(df_hist_yearly)
    df_diff = anomaly_df(da_2026, da_hist, var=var)

    print(
        f"[{var}] Data preparation complete in "
        f"{elapsed_text(perf_counter() - started)}",
        flush=True,
    )

    return df_2026, df_line, df_hist_yearly, df_hist, df_diff


def save_csv(var, df):
    suffix = "ocean_only" if OCEAN_ONLY else "all_cells"

    out = df.rename(columns={
        "mean": f"{var}_area_mean_mol_m-2",
        "mean_scaled": f"{var}_area_mean_1e16_molec_cm-2",
    })

    path = (
        f"{CSV_DIR}/{var}_2026_area_mean_timeseries_{suffix}_"
        f"{BBOX[0]}_{BBOX[1]}_{BBOX[2]}_{BBOX[3]}.csv"
    )

    out.to_csv(path, index=False)
    print(f"Saved CSV: {path}")


def plot_product(var):
    started = perf_counter()
    df_2026, df_line, df_hist_yearly, df_hist, df_diff = prepare(var)
    save_csv(var, df_2026)

    name = LABELS.get(var, var)
    ylabel = rf"{name} ocean mean [$\times 10^{{16}}$ molec cm$^{{-2}}$]"

    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(17, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1.5]},
    )

    for label, s, e, c in PERIODS:
        s, e = pd.Timestamp(s, tz="UTC"), pd.Timestamp(e, tz="UTC")
        ax1.axvspan(s, e + pd.Timedelta(days=1), color=c, alpha=0.45)
        ax1.text(
            s + (e - s) / 2,
            1.02,
            label,
            transform=ax1.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=12,
        )

    for color, (year, g) in zip(HIST_COLORS, df_hist_yearly.groupby("year")):
        ax1.plot(g.date, g.mean_scaled, color=color, lw=1.0, alpha=0.75, label=str(year))

    ax1.fill_between(
        df_hist.date,
        df_hist.hist_mean_scaled - df_hist.hist_std_scaled,
        df_hist.hist_mean_scaled + df_hist.hist_std_scaled,
        color="gray",
        alpha=0.18,
        lw=0,
    )

    ax1.plot(
        df_hist.date,
        df_hist.hist_mean_scaled,
        "o--",
        color="black",
        ms=3,
        lw=1.5,
        label="2022–2025 mean",
    )

    ax1.plot(df_line.date, df_line.mean_scaled, color="tab:red", lw=1.3)
    ax1.plot(df_2026.date, df_2026.mean_scaled, "o", color="tab:red", ms=3, label="2026")

    ax1.set_ylabel(ylabel)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)

    ax2.axhline(0, color="gray", lw=1)

    if len(df_diff):
        colors = np.where(df_diff.diff_mean_scaled >= 0, "tab:red", "tab:blue")

        ax2.bar(
            df_diff.date,
            df_diff.diff_mean_scaled,
            width=0.8,
            color=colors,
            edgecolor="black",
            linewidth=0.4,
        )

        ax2.errorbar(
            df_diff.date,
            df_diff.diff_mean_scaled,
            yerr=df_diff.diff_std_scaled,
            fmt="none",
            ecolor="black",
            elinewidth=0.8,
            capsize=2,
        )

        ymax = np.nanmax(np.abs(df_diff.diff_mean_scaled) + df_diff.diff_std_scaled)
        if np.isfinite(ymax) and ymax > 0:
            ax2.set_ylim(-1.15 * ymax, 1.15 * ymax)

    ax2.set_ylabel(r"Ocean anomaly [$\times 10^{16}$ molec cm$^{-2}$]")
    ax2.grid(alpha=0.3)

    for ax in (ax1, ax2):
        for t in ["2026-02-28", "2026-04-01"]:
            ax.axvline(pd.Timestamp(t, tz="UTC"), color="gray", ls="--", lw=1.2)

    ax2.set_xlim(START - pd.Timedelta(days=2), END + pd.Timedelta(days=2))
    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax2.xaxis.set_minor_locator(mdates.DayLocator(interval=1))

    fig.suptitle(
        rf"TROPOMI {name} ocean-only time series and anomaly "
        rf"({BBOX[2]}-{BBOX[3]}N, {BBOX[0]}-{BBOX[1]}E)",
        fontsize=16,
        y=0.93,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out = (
        f"{FIG_DIR}/{var}_2026_vs_2022_2025_timeseries_ocean_only_"
        f"{BBOX[0]}_{BBOX[1]}_{BBOX[2]}_{BBOX[3]}.png"
    )

    print(f"[{var}] Rendering figure...", flush=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(
        f"[{var}] Saved figure: {out} "
        f"(total {elapsed_text(perf_counter() - started)})",
        flush=True,
    )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    for var in PRODUCTS:
        print("=" * 60)
        print(f"Processing {var}")
        print("=" * 60)
        plot_product(var)
