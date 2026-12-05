"""Grid TROPOMI L2 NO2 orbits onto a daily 0.05 degree stack for the Strait of Malacca (Fig. S8).

Reads every year folder under config.TROPOMI_MALACCA_DIR / "NO2".
"""

from pathlib import Path
import sys
import warnings

import pandas as pd
import xarray as xr


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from s5p_utils import average_s5p_period  # noqa: E402


warnings.filterwarnings("ignore")

MALACCA_BBOX = config.MALACCA_BBOX

OUTPUT_NC_DIR = config.STACK_DIR
OUTPUT_CSV_DIR = config.TIMESERIES_DIR


def fix_time_order(ds):
    """Decode and monotonically sort the NetCDF time coordinate."""
    time = pd.to_datetime(ds["time"].values)
    return ds.assign_coords(time=("time", time)).sortby("time")


def fix_dataframe_time_order(df):
    """Decode and sort the time-series table by time."""
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    return df.sort_values("time").reset_index(drop=True)


def check_time_order(ds, name):
    """Print a quick check of the NetCDF time coordinate."""
    time = pd.to_datetime(ds["time"].values)

    print(f"\n{name}")
    print("Start time:", time.min())
    print("End time:  ", time.max())
    print("Number of timestamps:", len(time))
    print("Monotonic increasing:", time.is_monotonic_increasing)


def data_directories(product_dir, product):
    """Find data-bearing year folders without traversing local environments."""
    product = product.upper()
    candidates = [
        path
        for path in product_dir.iterdir()
        if path.is_dir() and path.name.isdigit()
    ]

    # Also support files placed directly in the product directory.
    candidates.append(product_dir)

    return [
        directory
        for directory in sorted(candidates)
        if any(
            product in path.name.upper()
            for path in directory.glob("*.nc*")
            if path.is_file()
        )
    ]


def preprocess_product(product, bbox=MALACCA_BBOX):
    """Grid one TROPOMI product and save its stack and area-mean series."""
    product_dir = config.TROPOMI_MALACCA_DIR / product
    directories = data_directories(product_dir, product)

    if not directories:
        print(f"Skipping {product}: no matching NetCDF files in {product_dir}")
        return

    dataframes = []
    stacks = []
    for directory in directories:
        print(f"\nProcessing {product} data in {directory.name}")
        _, dataframe, stack = average_s5p_period(
            root_dir=directory,
            product=product,
            bbox=bbox,
            qa_min=0.5,
            dlat=0.05,
            dlon=0.05,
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

    dataframe = pd.concat(dataframes, ignore_index=True)
    stack = xr.concat(stacks, dim="time")
    del stacks

    # Each year is already sorted; only re-sort (which copies) if needed.
    if not pd.Index(stack["time"].values).is_monotonic_increasing:
        stack = stack.sortby("time")
    dataframe = fix_dataframe_time_order(dataframe)

    check_time_order(stack, f"{product} stack")
    print(dataframe)

    encoding = {
        "column": {"zlib": True, "complevel": 4, "shuffle": True},
        "count": {"zlib": True, "complevel": 4, "shuffle": True},
    }

    bbox_label = "_".join(str(value) for value in bbox)
    stack.to_netcdf(
        OUTPUT_NC_DIR / f"{product}_gridded_stack_{bbox_label}.nc",
        encoding=encoding,
    )
    dataframe.to_csv(
        OUTPUT_CSV_DIR / f"{product}_historical_timeseries_{bbox_label}.csv",
        index=False,
    )


def main():
    OUTPUT_NC_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_CSV_DIR.mkdir(parents=True, exist_ok=True)

    for product in ("NO2",):
        preprocess_product(product)


if __name__ == "__main__":
    main()
