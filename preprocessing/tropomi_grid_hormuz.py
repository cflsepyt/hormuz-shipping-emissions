"""Grid TROPOMI L2 NO2 or SO2 orbits onto a daily 0.05 degree stack for the Hormuz domain.

Two stacks are used in the paper:

    python tropomi_grid_hormuz.py --product NO2 --start-year 2022 --end-year 2026 --no-year-suffix
    python tropomi_grid_hormuz.py --product SO2 --start-year 2022 --end-year 2026 --no-year-suffix
    python tropomi_grid_hormuz.py --product NO2 --start-year 2018 --end-year 2022

The first two feed Fig. 1 and Figs. S2, S3, S5 and S6; the 2022-2026 and
2018-2022 NO2 stacks together feed Fig. S8.
"""

from pathlib import Path
import argparse
import sys
import warnings

import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from s5p_utils import average_s5p_period  # noqa: E402


warnings.filterwarnings("ignore")

BBOX = config.HORMUZ_BBOX
DEFAULT_YEARS = tuple(range(2018, 2023))

def fix_time_order(ds):
    """
    Keep all timestamps, but make sure time is decoded and monotonically sorted.
    This preserves 2023/2026 data starting from Jan 1.
    """
    time = pd.to_datetime(ds["time"].values)

    ds = ds.assign_coords(time=("time", time))
    ds = ds.sortby("time")

    return ds


def fix_dataframe_time_order(df):
    """
    Sort the time-series CSV table by time.
    """
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)

    return df


def check_time_order(ds, name):
    """
    Print a quick check of the NetCDF time coordinate.
    """
    time = pd.to_datetime(ds["time"].values)

    print(f"\n{name}")
    print("Start time:", time.min())
    print("End time:  ", time.max())
    print("Number of timestamps:", len(time))
    print("Monotonic increasing:", time.is_monotonic_increasing)


def preprocess_product(product="NO2", years=DEFAULT_YEARS, bbox=BBOX, year_suffix=True):
    """Grid one product for selected year folders and save a new stack."""
    # Check outputs and inputs before the (hours-long) gridding starts.
    label = config.bbox_label(bbox)
    if year_suffix:
        label = f"{label}_{years[0]}_{years[-1]}"
    stack_path = config.STACK_DIR / f"{product}_gridded_stack_{label}.nc"
    csv_path = config.TIMESERIES_DIR / f"{product}_historical_timeseries_{label}.csv"
    if stack_path.exists() or csv_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {stack_path} or {csv_path}"
        )

    sources = [config.TROPOMI_DIR / product / str(year) for year in years]
    missing = [str(source) for source in sources if not source.exists()]
    if missing:
        raise FileNotFoundError(f"Missing year folders: {', '.join(missing)}")

    dataframes = []
    stacks = []

    for year, source in zip(years, sources):
        print(f"\nProcessing {product} {year}", flush=True)
        _, dataframe, stack = average_s5p_period(
            root_dir=source,
            product=product,
            bbox=bbox,
            qa_min=0.5,
            dlat=0.05,
            dlon=0.05,
            progress_interval=50,
        )
        # Shrink each year immediately (float64 -> float32, counts -> uint16).
        # Holding every year as float64 until the end exhausts memory.
        # Float32 is more than adequate for satellite-column precision.
        stack = fix_time_order(stack)
        stack = stack.assign(
            column=stack["column"].astype("float32"),
            count=stack["count"].astype("uint16"),
        )
        dataframes.append(dataframe)
        stacks.append(stack)
        del stack

    dataframe = fix_dataframe_time_order(pd.concat(dataframes, ignore_index=True))
    stack = xr.concat(stacks, dim="time")
    del stacks

    # Each year is already sorted; only re-sort (which copies) if needed.
    if not pd.Index(stack["time"].values).is_monotonic_increasing:
        stack = stack.sortby("time")
    check_time_order(stack, f"{product} {years[0]}-{years[-1]} stack")

    config.STACK_DIR.mkdir(parents=True, exist_ok=True)
    config.TIMESERIES_DIR.mkdir(parents=True, exist_ok=True)

    encoding = {
        "column": {"zlib": True, "complevel": 4, "shuffle": True},
        "count": {"zlib": True, "complevel": 4, "shuffle": True},
    }
    stack.to_netcdf(stack_path, encoding=encoding)
    dataframe.to_csv(csv_path, index=False)
    print(f"Saved stack: {stack_path}")
    print(f"Saved time series: {csv_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--product", default="NO2", choices=("NO2", "SO2"))
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--end-year", type=int, default=2022)
    parser.add_argument(
        "--no-year-suffix",
        action="store_true",
        help="name the output without the year range (used for the 2022-2026 stacks)",
    )
    args = parser.parse_args()
    if args.end_year < args.start_year:
        parser.error("--end-year must be greater than or equal to --start-year")
    preprocess_product(
        product=args.product,
        years=tuple(range(args.start_year, args.end_year + 1)),
        year_suffix=not args.no_year_suffix,
    )


if __name__ == "__main__":
    main()
