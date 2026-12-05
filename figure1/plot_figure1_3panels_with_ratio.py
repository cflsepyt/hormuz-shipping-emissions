# plot_figure1_3panels_with_ratios.py

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# ============================================================
# Settings
# ============================================================

SHIP_DIR = config.SHIP_DIR
OMI_DIR  = config.OMI_DIR
NC_DIR   = config.STACK_DIR

CEDS_NO_FILE  = config.CEDS_NO_FILE
CEDS_SO2_FILE = config.CEDS_SO2_FILE

BORDERS = config.BORDERS_FILE

OUT_DIR = config.FIG_DIR
OUT_PNG = OUT_DIR / "Figure1_OMI_TROPOMI_3panels.png"

BBOX = config.HORMUZ_BBOX
LON_MIN, LON_MAX, LAT_MIN, LAT_MAX = BBOX

MIN_DAYS = 45
SCALE = 6.022e19 / 1e16      # mol m-2 -> 1e16 molec cm-2
DU_TO_1E16 = 2.687           # DU -> 1e16 molec cm-2
MW_NO = 30.006               # g/mol
MW_SO2 = 64.066              # g/mol

SEASON_COLORS = {"DJF": "#2166ac", "MAM": "#4dac26", "JJA": "#d73027", "SON": "#f4a11d"}
YEAR_MARKERS = {2022: "o", 2023: "s", 2024: "^", 2025: "D", 2026: "P"}


# ============================================================
# Basic functions
# ============================================================

def linfit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    return slope, intercept, r


def add_season(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    m, y = df["date"].dt.month, df["date"].dt.year
    df["season"] = np.select(
        [m.isin([3, 4, 5]), m.isin([6, 7, 8]), m.isin([9, 10, 11])],
        ["MAM", "JJA", "SON"],
        default="DJF",
    )
    df["season_year"] = np.where(m == 12, y + 1, y)
    return df


def seas_stats(df, col):
    return (
        df.groupby(["season", "season_year"])[col]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
    )


def seasonal_merge(ship_daily, gas_daily, gas_col):
    ship = seas_stats(add_season(ship_daily), "ship_count")
    gas = seas_stats(add_season(gas_daily), gas_col)
    out = ship.merge(gas, on=["season", "season_year"], suffixes=("_ship", "_gas"))
    out = out[(out["n_ship"] >= MIN_DAYS) & (out["n_gas"] >= MIN_DAYS)].copy()
    out["xe"] = out["std_ship"] / np.sqrt(out["n_ship"])
    out["ye"] = out["std_gas"] / np.sqrt(out["n_gas"])
    return out


# ============================================================
# Ocean mask
# ============================================================

print("Building ocean mask ...")
world = gpd.read_file(BORDERS)
land_sub = world.cx[LON_MIN - 1:LON_MAX + 1, LAT_MIN - 1:LAT_MAX + 1]

try:
    land_poly = land_sub.union_all()
except AttributeError:
    land_poly = land_sub.unary_union

land_gdf = gpd.GeoDataFrame(geometry=[land_poly], crs="EPSG:4326")


def make_ocean_mask(lats, lons):
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lons, lats), crs="EPSG:4326")
    joined = gpd.sjoin(pts, land_gdf, how="left", predicate="within")
    return joined["index_right"].isna().to_numpy()


def ocean_mask_da(da):
    lon2d, lat2d = np.meshgrid(da.lon.values, da.lat.values)
    mask = make_ocean_mask(lat2d.ravel(), lon2d.ravel()).reshape(lon2d.shape)
    return xr.DataArray(mask, dims=("lat", "lon"), coords={"lat": da.lat, "lon": da.lon})


# ============================================================
# Load data
# ============================================================

def load_ship_daily():
    files = sorted(SHIP_DIR.glob("presence_daily_*.csv"))
    if not files:
        raise FileNotFoundError(SHIP_DIR)

    ships = pd.concat((pd.read_csv(f, parse_dates=["date"]) for f in files), ignore_index=True)
    ships = ships.groupby(["lat", "lon", "date"])["vessel_count"].sum().reset_index()

    cells = ships[["lat", "lon"]].drop_duplicates().reset_index(drop=True)
    cells["is_ocean"] = make_ocean_mask(cells["lat"].values, cells["lon"].values)

    ships = ships.merge(cells, on=["lat", "lon"])
    ships = ships[ships["is_ocean"]]

    return (
        ships.groupby("date")["vessel_count"]
        .sum()
        .reset_index()
        .rename(columns={"vessel_count": "ship_count"})
    )


def load_omi_so2_daily():
    files = sorted(OMI_DIR.glob("so2_*.csv"))
    if not files:
        raise FileNotFoundError(OMI_DIR)

    so2 = pd.concat((pd.read_csv(f, parse_dates=["date"]) for f in files), ignore_index=True)
    so2 = so2[so2["value"] > -5].copy()

    cells = so2[["lat", "lon"]].drop_duplicates().reset_index(drop=True)
    cells["is_ocean"] = make_ocean_mask(cells["lat"].values, cells["lon"].values)

    so2 = so2.merge(cells, on=["lat", "lon"])
    so2 = so2[so2["is_ocean"]]

    return (
        so2.groupby("date")["value"]
        .mean()
        .reset_index()
        .rename(columns={"value": "omi_so2"})
    )


def load_tropomi_daily(var):
    path = NC_DIR / f"{var}_gridded_stack_{LON_MIN}_{LON_MAX}_{LAT_MIN}_{LAT_MAX}.nc"
    if not path.exists():
        raise FileNotFoundError(path)

    with xr.open_dataset(path) as ds:
        da = ds["column"].load()

    da["time"] = pd.to_datetime(da.time.values, utc=True)
    da = da.assign_coords(date=("time", pd.to_datetime(da.time.values).date))
    da = da.groupby("date").mean("time", skipna=True)
    da = da.where(ocean_mask_da(da))

    w = np.cos(np.deg2rad(da.lat))
    ts = da.weighted(w).mean(("lat", "lon"), skipna=True)

    return pd.DataFrame({
        "date": pd.to_datetime(ts.date.values),
        var.lower(): ts.values * SCALE,
    }).dropna()


# ============================================================
# CEDS bottom-up ratio
# ============================================================

def grid_area_m2(lat, lon):
    R = 6371000.0
    dlat = np.abs(np.nanmedian(np.diff(lat)))
    dlon = np.abs(np.nanmedian(np.diff(lon)))

    lat_e = np.deg2rad(np.r_[lat[0] - dlat / 2, lat + dlat / 2])
    lon_e = np.deg2rad(np.r_[lon[0] - dlon / 2, lon + dlon / 2])

    area = R**2 * np.outer(
        np.abs(np.sin(lat_e[1:]) - np.sin(lat_e[:-1])),
        np.abs(lon_e[1:] - lon_e[:-1]),
    )

    return xr.DataArray(area, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})


def load_ceds_monthly(path, var, mw):
    with xr.open_dataset(path) as ds:
        da = ds[var].sel(lon=slice(LON_MIN, LON_MAX), lat=slice(LAT_MIN, LAT_MAX)).load()

    da = da.where(ocean_mask_da(da.isel(time=0)))
    area = grid_area_m2(da.lat.values, da.lon.values)

    # kg m-2 s-1 -> mol s-1 over domain
    total = (da * area * 1000.0 / mw).sum(("lat", "lon"), skipna=True)

    return pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=total.sizes["time"], freq="MS"),
        var.lower(): total.values,
    })


def print_ratios(ship_daily, omi, no2, so2):
    no2_djf = no2[no2["season"] == "DJF"]

    f_no2 = linfit(no2_djf["mean_ship"], no2_djf["mean_gas"])
    f_omi = linfit(omi["mean_ship"], omi["mean_gas"])
    f_tso2 = linfit(so2["mean_ship"], so2["mean_gas"])

    print("\n===================================================")
    print("Satellite-derived NO2/SO2 ratios")
    print("===================================================")

    if f_no2 and f_omi and f_tso2:
        s_no2, _, r_no2 = f_no2
        s_omi, _, r_omi = f_omi
        s_tso2, _, r_tso2 = f_tso2

        s_omi_1e16 = s_omi * DU_TO_1E16

        print(f"TROPOMI NO2 DJF slope      = {s_no2:.4e}, r = {r_no2:.2f}")
        print(f"OMI SO2 all-season slope   = {s_omi:.4e} DU, r = {r_omi:.2f}")
        print(f"TROPOMI SO2 all-season     = {s_tso2:.4e}, r = {r_tso2:.2f}")
        print(f"NO2 / OMI SO2              = {s_no2 / s_omi_1e16:.4f}")
        print(f"NO2 / TROPOMI SO2          = {s_no2 / s_tso2:.4f}")
    else:
        print("Satellite fit failed.")

    print("\n===================================================")
    print("CEDS bottom-up shipping NO/SO2 ratio")
    print("===================================================")

    ship_m = ship_daily.copy()
    ship_m["date"] = pd.to_datetime(ship_m["date"])
    ship_m = (
        ship_m[ship_m["date"].dt.year == 2023]
        .set_index("date")["ship_count"]
        .resample("MS")
        .mean()
        .reset_index()
    )

    ceds_no = load_ceds_monthly(CEDS_NO_FILE, "NO_shp", MW_NO)
    ceds_so2 = load_ceds_monthly(CEDS_SO2_FILE, "SO2_shp", MW_SO2)

    df = ship_m.merge(ceds_no, on="date").merge(ceds_so2, on="date")

    f_no = linfit(df["ship_count"], df["no_shp"])
    f_so2 = linfit(df["ship_count"], df["so2_shp"])

    if f_no and f_so2:
        s_no, _, r_no = f_no
        s_so2, _, r_so2 = f_so2
        print(f"CEDS NO_shp slope          = {s_no:.4e} mol s-1 per vessel, r = {r_no:.2f}")
        print(f"CEDS SO2_shp slope         = {s_so2:.4e} mol s-1 per vessel, r = {r_so2:.2f}")
        print(f"CEDS NO / SO2              = {s_no / s_so2:.4f}")
    else:
        print("CEDS fit failed.")

    print("===================================================\n")


# ============================================================
# Plot
# ============================================================

def plot_panel(ax, df, title, ylabel, panel_label):
    for _, row in df.iterrows():
        season = row["season"]
        year = int(row["season_year"])

        ax.errorbar(
            row["mean_ship"], row["mean_gas"],
            xerr=row["xe"], yerr=row["ye"],
            fmt=YEAR_MARKERS.get(year, "o"),
            color=SEASON_COLORS.get(season, "gray"),
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=0.8,
            capsize=3,
            elinewidth=1.1,
            alpha=0.9,
            zorder=3,
        )

    fit = linfit(df["mean_ship"], df["mean_gas"])
    if fit:
        slope, intercept, r = fit
        x = np.linspace(df["mean_ship"].min() * 0.97, df["mean_ship"].max() * 1.03, 200)
        ax.plot(x, intercept + slope * x, "k-", lw=1.8, label=f"Linear fit (r = {r:.2f})")

    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title(rf"$\bf{{({panel_label})}}$ {title}", loc="left", fontsize=12, pad=8)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(alpha=0.25)


def main():
    print("Loading ship data ...")
    ship_daily = load_ship_daily()

    print("Loading OMI SO2 ...")
    omi = seasonal_merge(ship_daily, load_omi_so2_daily(), "omi_so2")

    print("Loading TROPOMI NO2 ...")
    no2 = seasonal_merge(ship_daily, load_tropomi_daily("NO2"), "no2")

    print("Loading TROPOMI SO2 ...")
    so2 = seasonal_merge(ship_daily, load_tropomi_daily("SO2"), "so2")

    print_ratios(ship_daily, omi, no2, so2)

    fig, axs = plt.subplots(3, 1, figsize=(10.5, 10), sharex=True)

    plot_panel(axs[0], omi, "OMI SO$_2$", "OMI SO$_2$ column [DU]", "a")
    plot_panel(axs[1], no2, "TROPOMI NO$_2$", r"TROPOMI NO$_2$ [$\times 10^{16}$ molec cm$^{-2}$]", "b")
    plot_panel(axs[2], so2, "TROPOMI SO$_2$", r"TROPOMI SO$_2$ [$\times 10^{16}$ molec cm$^{-2}$]", "c")

    axs[-1].set_xlabel("Ship number (daily vessel count summed over ocean domain)", fontsize=11)

    season_handles = [mpatches.Patch(color=c, label=s) for s, c in SEASON_COLORS.items()]
    year_handles = [
        mlines.Line2D([], [], marker=m, color="0.35", linestyle="None", markersize=8, label=str(y))
        for y, m in YEAR_MARKERS.items()
    ]

    fig.legend(season_handles, [h.get_label() for h in season_handles],
               title="Season", loc="upper left", bbox_to_anchor=(0.84, 0.66),
               frameon=True, fontsize=9, title_fontsize=10)

    fig.legend(year_handles, [h.get_label() for h in year_handles],
               title="Year", loc="upper left", bbox_to_anchor=(0.84, 0.46),
               frameon=True, fontsize=9, title_fontsize=10)

    fig.subplots_adjust(left=0.10, right=0.80, top=0.96, bottom=0.08, hspace=0.22)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
