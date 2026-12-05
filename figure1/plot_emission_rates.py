import re
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


SHIP_DIR = config.SHIP_DIR
OMI_DIR = config.OMI_DIR
SAT_DIR = config.STACK_DIR
GC_DIR = config.GEOSCHEM_DIR
NO_INV = config.CEDS_NO_FILE
SO2_INV = config.CEDS_SO2_FILE
BORDERS = config.BORDERS_FILE

OUT_PNG = config.FIG_DIR / "Figure1_estimated_emission_rates.png"
BBOX = config.HORMUZ_BBOX
LON_MIN, LON_MAX, LAT_MIN, LAT_MAX = BBOX
MIN_DAYS = 45
MIN_FLUX = 1e-15  # mol cm-2 s-1; avoids dividing by tiny inventory flux

AVOGADRO = 6.02214076e23
DU_TO_MOL_CM2 = 2.687e16 / AVOGADRO
MW_NO = 30.006
MW_SO2 = 64.066
M_AIR = 0.0289647
G = 9.80665

SEASONS = ["DJF", "MAM", "JJA", "SON"]
SEASON_COLORS = {"DJF": "#2166ac", "MAM": "#4dac26", "JJA": "#d73027", "SON": "#f4a11d"}
YEAR_MARKERS = {2022: "o", 2023: "s", 2024: "^", 2025: "D", 2026: "P"}


def season_name(date):
    m = pd.Timestamp(date).month
    return "MAM" if m in (3, 4, 5) else "JJA" if m in (6, 7, 8) else "SON" if m in (9, 10, 11) else "DJF"


def add_season(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    m = df["date"].dt.month
    df["season"] = [season_name(d) for d in df["date"]]
    df["season_year"] = np.where(m == 12, df["date"].dt.year + 1, df["date"].dt.year)
    return df


def seas_stats(df, col):
    return df.groupby(["season", "season_year"])[col].agg(mean="mean", std="std", n="count").reset_index()


def seasonal_merge(ship_daily, emis_daily, col):
    ship = seas_stats(add_season(ship_daily), "ship_count")
    emis = seas_stats(add_season(emis_daily), col)
    out = ship.merge(emis, on=["season", "season_year"], suffixes=("_ship", "_gas"))
    out = out[(out["n_ship"] >= MIN_DAYS) & (out["n_gas"] >= MIN_DAYS)].copy()
    out["xe"] = out["std_ship"] / np.sqrt(out["n_ship"])
    out["ye"] = out["std_gas"] / np.sqrt(out["n_gas"])
    return out


def linfit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    return slope, intercept, np.corrcoef(x, y)[0, 1]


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
    return gpd.sjoin(pts, land_gdf, how="left", predicate="within")["index_right"].isna().to_numpy()


def ocean_mask_da(lat, lon):
    lon2d, lat2d = np.meshgrid(lon, lat)
    mask = make_ocean_mask(lat2d.ravel(), lon2d.ravel()).reshape(lat2d.shape)
    return xr.DataArray(mask, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})


def grid_area_m2(lat, lon):
    dlat, dlon = np.abs(np.nanmedian(np.diff(lat))), np.abs(np.nanmedian(np.diff(lon)))
    lat_e = np.deg2rad(np.r_[lat[0] - dlat / 2, lat + dlat / 2])
    lon_e = np.deg2rad(np.r_[lon[0] - dlon / 2, lon + dlon / 2])
    area = 6371000.0**2 * np.outer(
        np.abs(np.sin(lat_e[1:]) - np.sin(lat_e[:-1])),
        np.abs(lon_e[1:] - lon_e[:-1]),
    )
    return xr.DataArray(area, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})


def load_ship_daily():
    files = sorted(SHIP_DIR.glob("presence_daily_*.csv"))
    if not files:
        raise FileNotFoundError(f"No ship files found in {SHIP_DIR}")
    ships = pd.concat((pd.read_csv(f, parse_dates=["date"]) for f in files), ignore_index=True)
    ships = ships.groupby(["lat", "lon", "date"])["vessel_count"].sum().reset_index()
    cells = ships[["lat", "lon"]].drop_duplicates().reset_index(drop=True)
    cells["is_ocean"] = make_ocean_mask(cells["lat"].values, cells["lon"].values)
    ships = ships.merge(cells, on=["lat", "lon"])
    return ships[ships["is_ocean"]].groupby("date")["vessel_count"].sum().reset_index(name="ship_count")


def inventory_varnames(ds, species):
    """Return all CEDS sector variables for one species, e.g. NO_agr ... NO_shp."""
    pattern = re.compile(rf"^{re.escape(species)}_[A-Za-z0-9]+$")
    out = []
    for name, da in ds.data_vars.items():
        if pattern.match(name) and {"time", "lat", "lon"}.issubset(da.dims):
            out.append(name)
    if not out:
        raise ValueError(f"No variables like {species}_* found in {ds.encoding.get('source', 'dataset')}")
    return sorted(out)


def load_inventory_flux(path, species, mw_g_mol, lat, lon):
    """
    Load total anthropogenic emission flux from all sector variables in one CEDS file.

    The inventory is kg m-2 s-1 for each sector. This function sums all variables
    matching '<species>_*', such as NO_agr, NO_ene, ..., NO_shp, then converts to
    mol cm-2 s-1 and returns seasonal means interpolated to the GEOS-Chem grid.
    """
    with xr.open_dataset(path) as ds:
        varnames = inventory_varnames(ds, species)
        sectors = [v.split("_", 1)[1] for v in varnames]
        print(f"  {path.name}: using {len(varnames)} {species} sectors: {', '.join(sectors)}")

        pieces = [ds[v].sel(lon=slice(LON_MIN, LON_MAX), lat=slice(LAT_MIN, LAT_MAX)) for v in varnames]
        da = xr.concat(pieces, dim=xr.IndexVariable("sector", sectors)).sum("sector").load()

    da = da * 1000.0 / mw_g_mol / 1e4  # kg m-2 s-1 -> mol cm-2 s-1
    dates = pd.date_range("2023-01-01", periods=da.sizes["time"], freq="MS")
    da = da.assign_coords(time=dates, season=("time", [season_name(d) for d in dates]))
    return da.groupby("season").mean("time").interp(lat=lat, lon=lon)


def gc_layer_air_mol_cm2(ds):
    # ilev is the GEOS-Chem hybrid interface coordinate, equal to A/P0 + B.
    # No PS field is stored in these SpeciesConc files, so use the file's
    # reference-pressure coordinate rather than an external sea-level pressure.
    p_edge_hpa = ds["ilev"].values * float(ds["P0"].values)
    dp_pa = np.abs(np.diff(p_edge_hpa)) * 100.0
    return xr.DataArray(dp_pa / (G * M_AIR) / 1e4, dims=("lev",), coords={"lev": ds["lev"]})


def gc_daily_column(ds, varname):
    air = gc_layer_air_mol_cm2(ds)
    return (ds[varname].mean("time") * air).sum("lev").load()


def load_lifetimes():
    files = sorted(GC_DIR.glob("GEOSChem.SpeciesConc.*_0000z.nc4"))
    if not files:
        raise FileNotFoundError(f"No GEOS-Chem SpeciesConc files found in {GC_DIR}")

    sums = defaultdict(lambda: {"n": 0, "no2": None, "so2": None})

    with xr.open_dataset(files[0]) as ds0:
        lat = ds0.lat.sel(lat=slice(LAT_MIN, LAT_MAX)).values
        lon = ds0.lon.sel(lon=slice(LON_MIN, LON_MAX)).values

    ocean = ocean_mask_da(lat, lon)

    # Main modification:
    # These are now TOTAL inventory fluxes from all sectors, not only *_shp.
    no_flux = load_inventory_flux(NO_INV, "NO", MW_NO, lat, lon).where(ocean)
    so2_flux = load_inventory_flux(SO2_INV, "SO2", MW_SO2, lat, lon).where(ocean)

    area_cm2 = (grid_area_m2(lat, lon) * 1e4).where(ocean)

    for i, path in enumerate(files, 1):
        date = pd.to_datetime(re.search(r"(\d{8})_", path.name).group(1), format="%Y%m%d")
        season = season_name(date)

        with xr.open_dataset(path) as ds:
            sub = ds.sel(lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX))
            no2 = gc_daily_column(sub, "SpeciesConcVV_NO2").where(ocean)
            so2 = gc_daily_column(sub, "SpeciesConcVV_SO2").where(ocean)

        sums[season]["no2"] = no2 if sums[season]["no2"] is None else sums[season]["no2"] + no2
        sums[season]["so2"] = so2 if sums[season]["so2"] is None else sums[season]["so2"] + so2
        sums[season]["n"] += 1

        if i % 200 == 0:
            print(f"  processed {i}/{len(files)} GC files")

    tau = {}
    for season in SEASONS:
        if sums[season]["n"] == 0:
            raise ValueError(f"No GEOS-Chem files found for season {season}")

        no2_col = sums[season]["no2"] / sums[season]["n"]
        so2_col = sums[season]["so2"] / sums[season]["n"]

        no_flux_s = no_flux.sel(season=season)
        so2_flux_s = so2_flux.sel(season=season)

        no_flux_use = no_flux_s.where(no_flux_s > MIN_FLUX)
        so2_flux_use = so2_flux_s.where(so2_flux_s > MIN_FLUX)

        tau[(season, "NO2")] = (no2_col / no_flux_s).where(no_flux_s > MIN_FLUX)
        tau[(season, "SO2")] = (so2_col / so2_flux_s).where(so2_flux_s > MIN_FLUX)

        tau_no2_domain = (no2_col * area_cm2).sum(skipna=True) / (no_flux_use * area_cm2).sum(skipna=True)
        tau_so2_domain = (so2_col * area_cm2).sum(skipna=True) / (so2_flux_use * area_cm2).sum(skipna=True)

        print(
            f"{season}: tau_NO2 mean={float(tau[(season, 'NO2')].mean(skipna=True)) / 3600:.2f} h, "
            f"weighted={float(tau_no2_domain) / 3600:.2f} h; "
            f"tau_SO2 mean={float(tau[(season, 'SO2')].mean(skipna=True)) / 3600:.2f} h, "
            f"weighted={float(tau_so2_domain) / 3600:.2f} h"
        )

    return tau


def satellite_total_emissions(var, tau):
    path = SAT_DIR / f"{var}_gridded_stack_{LON_MIN}_{LON_MAX}_{LAT_MIN}_{LAT_MAX}.nc"
    with xr.open_dataset(path) as ds:
        da = ds["column"].load()

    da["time"] = pd.to_datetime(da.time.values, utc=True)
    da = da.assign_coords(date=("time", pd.to_datetime(da.time.values).date))
    da = da.groupby("date").mean("time", skipna=True)
    da = da.where(ocean_mask_da(da.lat.values, da.lon.values)) / 1e4
    area_cm2 = grid_area_m2(da.lat.values, da.lon.values) * 1e4

    pieces = []
    for season in SEASONS:
        dates = [d for d in da.date.values if season_name(d) == season]
        if not dates:
            continue

        tau_i = tau[(season, var)].interp(lat=da.lat, lon=da.lon)
        total = (da.sel(date=dates) / tau_i * area_cm2).sum(
            ("lat", "lon"), skipna=True, min_count=1
        )
        pieces.append(pd.DataFrame({"date": pd.to_datetime(total.date.values), var.lower(): total.values}))

    if not pieces:
        return pd.DataFrame(columns=["date", var.lower()])

    return pd.concat(pieces, ignore_index=True).dropna()


def omi_total_emissions(tau):
    files = sorted(OMI_DIR.glob("so2_*.csv"))
    if not files:
        raise FileNotFoundError(f"No OMI CSV files found in {OMI_DIR}")

    omi = pd.concat((pd.read_csv(f, parse_dates=["date"]) for f in files), ignore_index=True)
    omi = omi[omi["value"] > -5].copy()

    cells = omi[["lat", "lon"]].drop_duplicates().reset_index(drop=True)
    cells["is_ocean"] = make_ocean_mask(cells["lat"].values, cells["lon"].values)

    lat = np.array(sorted(cells.loc[cells["is_ocean"], "lat"].unique()))
    lon = np.array(sorted(cells.loc[cells["is_ocean"], "lon"].unique()))

    area = grid_area_m2(lat, lon).to_dataframe(name="area_m2").reset_index()
    omi = omi.merge(cells[cells["is_ocean"]], on=["lat", "lon"]).merge(area, on=["lat", "lon"])
    omi["season"] = [season_name(d) for d in omi["date"]]

    out = []
    for season in SEASONS:
        tau_df = tau[(season, "SO2")].interp(lat=lat, lon=lon).to_dataframe(name="tau").reset_index()
        part = omi[omi["season"] == season].merge(tau_df, on=["lat", "lon"])
        part["emis"] = part["value"] * DU_TO_MOL_CM2 / part["tau"] * part["area_m2"] * 1e4
        out.append(part.groupby("date")["emis"].sum(min_count=1).reset_index(name="omi_so2"))

    return pd.concat(out, ignore_index=True).dropna()


def plot_panel(ax, df, title, ylabel, label):
    for _, row in df.iterrows():
        season, year = row["season"], int(row["season_year"])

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
    ax.set_title(rf"$\bf{{({label})}}$ {title}", loc="left", fontsize=14, pad=8)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.grid(alpha=0.25)


def main():
    print("Loading ship counts ...")
    ship_daily = load_ship_daily()

    print("Computing seasonal GC lifetimes with total inventory emissions ...")
    tau = load_lifetimes()

    print("Estimating satellite emission rates ...")
    omi = seasonal_merge(ship_daily, omi_total_emissions(tau), "omi_so2")
    no2 = seasonal_merge(ship_daily, satellite_total_emissions("NO2", tau), "no2")
    so2 = seasonal_merge(ship_daily, satellite_total_emissions("SO2", tau), "so2")

    fig, axs = plt.subplots(3, 1, figsize=(10.5, 10), sharex=True)
    ylabel = r"[mol s$^{-1}$]"

    plot_panel(axs[0], omi, "OMI SO$_2$ estimated SO$_x$", ylabel, "a")
    plot_panel(axs[1], no2, "TROPOMI NO$_2$ estimated NO$_x$", ylabel, "b")
    plot_panel(axs[2], so2, "TROPOMI SO$_2$ estimated SO$_x$", ylabel, "c")

    axs[-1].set_xlabel("Ship number (daily vessel count summed over ocean domain)", fontsize=12)

    season_handles = [mpatches.Patch(color=c, label=s) for s, c in SEASON_COLORS.items()]
    year_handles = [
        mlines.Line2D([], [], marker=m, color="0.35", linestyle="None", markersize=8, label=str(y))
        for y, m in YEAR_MARKERS.items()
    ]

    fig.legend(
        handles=season_handles,
        title="Season",
        loc="upper left",
        bbox_to_anchor=(0.84, 0.66),
        frameon=True,
    )
    fig.legend(
        handles=year_handles,
        title="Year",
        loc="upper left",
        bbox_to_anchor=(0.84, 0.46),
        frameon=True,
    )

    fig.subplots_adjust(left=0.10, right=0.80, top=0.96, bottom=0.08, hspace=0.22)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()