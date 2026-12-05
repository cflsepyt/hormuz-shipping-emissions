"""Plot ocean-only monthly TROPOMI NO2 climatologies for two straits.

For each region, the first two heatmap rows are the monthly climatological
means for the two year ranges in PERIODS.  The third row is the latter minus
the former.  All spatial averages are cosine-latitude weighted and restricted to
ocean grid-cell centres.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cartopy.io.shapereader as shpreader
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.prepared import prep


PERIODS = ((2018, 2019), (2023, 2025))
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MOLECULES_1E15 = 6.02214076e23 / 1e4 / 1e15
PERIOD_LABELS = [f"{start}-{end}" for start, end in PERIODS]
DIFFERENCE_LABEL = f"({PERIOD_LABELS[1]}) - ({PERIOD_LABELS[0]})"

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

_MALACCA = config.bbox_label(config.MALACCA_BBOX)
_HORMUZ = config.bbox_label(config.HORMUZ_BBOX)

REGIONS = {
    "Strait of Malacca": {
        "stacks": [config.STACK_DIR / f"NO2_gridded_stack_{_MALACCA}.nc"],
        "mask": config.MASK_DIR / f"ocean_mask_{_MALACCA}.nc",
    },
    "Strait of Hormuz": {
        "stacks": [
            config.STACK_DIR / f"NO2_gridded_stack_{_HORMUZ}_2018_2022.nc",
            config.STACK_DIR / f"NO2_gridded_stack_{_HORMUZ}.nc"],
        "mask": config.MASK_DIR / f"ocean_mask_{_HORMUZ}.nc",
    },
}

OUTPUT_FIGURE = config.FIG_DIR / "TROPOMI_NO2_monthly_ocean_only_Malacca_Hormuz.png"
OUTPUT_TABLE = config.TABLE_DIR / "TableS3_TROPOMI_NO2_monthly_ocean_only_Malacca_Hormuz.csv"


def load_or_create_ocean_mask(template: xr.DataArray, path: Path) -> xr.DataArray:
    """Load a matching mask, or create one from Natural Earth 10 m land."""
    if path.exists():
        with xr.open_dataset(path) as ds:
            name = "ocean_mask" if "ocean_mask" in ds else list(ds.data_vars)[0]
            candidate = ds[name].load().astype(bool)
        if (
            candidate.sizes == {"lat": template.sizes["lat"], "lon": template.sizes["lon"]}
            and np.allclose(candidate.lat, template.lat)
            and np.allclose(candidate.lon, template.lon)
        ):
            return candidate

    land_path = shpreader.natural_earth("10m", "physical", "land")
    land_geometry = unary_union(list(shpreader.Reader(land_path).geometries()))
    lon2d, lat2d = np.meshgrid(template.lon.values, template.lat.values)
    if hasattr(shapely, "contains_xy"):
        shapely.prepare(land_geometry)
        is_land = shapely.contains_xy(land_geometry, lon2d, lat2d)
    else:
        prepared = prep(land_geometry)
        is_land = np.array(
            [prepared.contains(Point(x, y)) for x, y in zip(lon2d.ravel(), lat2d.ravel())]
        ).reshape(lon2d.shape)

    mask = xr.DataArray(
        ~is_land,
        dims=("lat", "lon"),
        coords={"lat": template.lat, "lon": template.lon},
        name="ocean_mask",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    mask.astype("uint8").to_netcdf(path)
    print(f"Created ocean mask: {path}")
    return mask


def stack_ocean_timeseries(path: Path, mask: xr.DataArray, block_size: int = 32) -> pd.DataFrame:
    """Reduce one gridded stack to per-overpass ocean-only spatial means."""
    rows = []
    with xr.open_dataset(path) as ds:
        da = ds["column"] if "column" in ds else ds[list(ds.data_vars)[0]]
        if not (
            da.sizes["lat"] == mask.sizes["lat"]
            and da.sizes["lon"] == mask.sizes["lon"]
            and np.allclose(da.lat, mask.lat)
            and np.allclose(da.lon, mask.lon)
        ):
            raise ValueError(f"Ocean mask grid does not match {path}")

        times = pd.to_datetime(da.time.values)
        keep = np.flatnonzero((times.year >= PERIODS[0][0]) & (times.year <= PERIODS[1][1]))
        weights = np.cos(np.deg2rad(da.lat.values))[:, None] * mask.values

        for start in range(0, len(keep), block_size):
            indices = keep[start : start + block_size]
            values = np.asarray(da.isel(time=indices).values, dtype=np.float64)
            valid_weights = np.where(np.isfinite(values), weights[None, :, :], 0.0)
            numerator = np.nansum(values * weights[None, :, :], axis=(1, 2))
            denominator = np.sum(valid_weights, axis=(1, 2))
            means = np.divide(
                numerator,
                denominator,
                out=np.full(len(indices), np.nan),
                where=denominator > 0,
            )
            rows.extend(zip(times[indices], means))

    return pd.DataFrame(rows, columns=["time", "mean_mol_m2"])


def monthly_climatologies(region: str, settings: dict) -> tuple[np.ndarray, pd.DataFrame]:
    first_stack = settings["stacks"][0]
    if not first_stack.exists():
        raise FileNotFoundError(first_stack)
    with xr.open_dataset(first_stack) as ds:
        template = ds["column"] if "column" in ds else ds[list(ds.data_vars)[0]]
        mask = load_or_create_ocean_mask(template, settings["mask"])

    frames = []
    for stack in settings["stacks"]:
        if not stack.exists():
            raise FileNotFoundError(stack)
        print(f"Reading {region}: {stack}")
        frames.append(stack_ocean_timeseries(stack, mask))

    data = pd.concat(frames, ignore_index=True).drop_duplicates("time").sort_values("time")
    data = data.dropna(subset=["mean_mol_m2"])
    data["date"] = data.time.dt.floor("D")
    # Give each day equal weight even when two adjacent satellite orbits cross
    # the region on the same day.
    daily = data.groupby("date", as_index=False).mean(numeric_only=True)
    daily["year"] = daily.date.dt.year
    daily["month"] = daily.date.dt.month
    # Give each year-month equal weight in each multi-year climatology.
    year_month = daily.groupby(["year", "month"], as_index=False).mean(numeric_only=True)

    values = []
    records = []
    for (start, end), label in zip(PERIODS, PERIOD_LABELS):
        period = year_month[year_month.year.between(start, end)]
        grouped = period.groupby("month")["mean_mol_m2"].agg(["mean", "count"])
        row = grouped["mean"].reindex(range(1, 13)).to_numpy() * MOLECULES_1E15
        values.append(row)
        for month, value in enumerate(row, start=1):
            records.append(
                {
                    "region": region,
                    "row": label,
                    "month": month,
                    "NO2_1e15_molec_cm-2": value,
                    "n_year_months": int(grouped["count"].get(month, 0)),
                }
            )

    difference = values[1] - values[0]
    values.append(difference)
    for month, value in enumerate(difference, start=1):
        records.append(
            {
                "region": region,
                "row": DIFFERENCE_LABEL,
                "month": month,
                "NO2_1e15_molec_cm-2": value,
                "n_year_months": np.nan,
            }
        )
    return np.vstack(values), pd.DataFrame(records)


def annotate_row(ax, values: np.ndarray, y: float, norm, cmap) -> None:
    for month, value in enumerate(values):
        if not np.isfinite(value):
            text, color = "NA", "black"
        else:
            text = f"{value:.2f}"
            rgba = cmap(norm(value))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            color = "black" if luminance > 0.55 else "white"
        ax.text(month + 0.5, y, text, ha="center", va="center", fontsize=8, color=color)


def plot_heatmap(results: dict[str, np.ndarray]) -> None:
    absolute = np.concatenate([values[:2].ravel() for values in results.values()])
    differences = np.concatenate([values[2].ravel() for values in results.values()])
    absolute_max = np.nanmax(absolute)
    difference_max = np.nanmax(np.abs(differences))
    absolute_norm = mcolors.Normalize(vmin=0, vmax=absolute_max)
    difference_norm = mcolors.TwoSlopeNorm(
        vmin=-difference_max,
        vcenter=0,
        vmax=difference_max,
    )
    absolute_cmap = plt.get_cmap("YlOrRd")
    difference_cmap = plt.get_cmap("RdBu_r")

    fig, axes = plt.subplots(2, 1, figsize=(15, 6.5), sharex=True)
    row_labels = [f"TROPOMI NO$_2$\n{label}" for label in PERIOD_LABELS]
    row_labels.append(f"Difference\n{PERIOD_LABELS[1]} minus\n{PERIOD_LABELS[0]}")

    for ax, (region, values) in zip(axes, results.items()):
        ax.pcolormesh(
            np.arange(13),
            np.arange(3),
            values[:2],
            cmap=absolute_cmap,
            norm=absolute_norm,
            shading="flat",
            edgecolors="white",
            linewidth=1.2,
        )
        ax.pcolormesh(
            np.arange(13),
            np.array([2, 3]),
            values[2:3],
            cmap=difference_cmap,
            norm=difference_norm,
            shading="flat",
            edgecolors="white",
            linewidth=1.2,
        )
        annotate_row(ax, values[0], 0.5, absolute_norm, absolute_cmap)
        annotate_row(ax, values[1], 1.5, absolute_norm, absolute_cmap)
        annotate_row(ax, values[2], 2.5, difference_norm, difference_cmap)
        ax.set_title(region, loc="left", fontsize=13, fontweight="bold")
        ax.set_yticks([0.5, 1.5, 2.5], labels=row_labels)
        ax.set_ylim(3, 0)
        ax.set_xlim(0, 12)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

    axes[-1].set_xticks(np.arange(12) + 0.5, labels=MONTHS)
    fig.suptitle("Ocean-only monthly mean TROPOMI NO$_2$", fontsize=16, y=0.99)
    fig.subplots_adjust(left=0.16, right=0.99, top=0.91, bottom=0.19, hspace=0.35)

    absolute_sm = plt.cm.ScalarMappable(norm=absolute_norm, cmap=absolute_cmap)
    difference_sm = plt.cm.ScalarMappable(norm=difference_norm, cmap=difference_cmap)
    cax1 = fig.add_axes([0.18, 0.07, 0.31, 0.025])
    cax2 = fig.add_axes([0.61, 0.07, 0.31, 0.025])
    cb1 = fig.colorbar(absolute_sm, cax=cax1, orientation="horizontal")
    cb2 = fig.colorbar(difference_sm, cax=cax2, orientation="horizontal")
    cb1.set_label(r"NO$_2$ [$10^{15}$ molecules cm$^{-2}$]")
    cb2.set_label(r"Change [$10^{15}$ molecules cm$^{-2}$]")

    OUTPUT_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FIGURE, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {OUTPUT_FIGURE}")


def main() -> None:
    results = {}
    tables = []
    for region, settings in REGIONS.items():
        results[region], table = monthly_climatologies(region, settings)
        tables.append(table)

    OUTPUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(OUTPUT_TABLE, index=False)
    print(f"Saved values: {OUTPUT_TABLE}")
    plot_heatmap(results)


if __name__ == "__main__":
    main()
