from pathlib import Path
import re
from time import perf_counter
import numpy as np
import pandas as pd
import xarray as xr


def open_s5p_product(path):
    """
    Open the PRODUCT group in Sentinel-5P files.

    S5P files contain a ``delta_time`` variable whose CF time metadata is not
    decoded consistently by all xarray/cftime versions (in particular, units
    such as ``milliseconds since ...Z``).  None of the processing below needs
    that variable decoded: observation times are read from the ISO-formatted
    ``time_utc`` variable instead.  Disabling automatic time decoding here
    therefore avoids rejecting otherwise valid products without changing the
    timestamps returned by :func:`get_time_from_file`.
    """
    try:
        return xr.open_dataset(
            path,
            group="PRODUCT",
            engine="netcdf4",
            mask_and_scale=True,
            decode_times=False,
        )
    except Exception:
        return xr.open_dataset(
            path,
            group="PRODUCT",
            mask_and_scale=True,
            decode_times=False,
        )


def column_variable(ds):
    """
    Automatically choose the variable to load
    """
    candidates = [
        "nitrogendioxide_tropospheric_column",
        "sulfurdioxide_total_vertical_column",
    ]

    for v in candidates:
        if v in ds:
            return v

    possible = []
    for v in ds.data_vars:
        name = v.lower()
        if (
            "column" in name
            and "precision" not in name
            and "qa" not in name
            and "averaging" not in name
        ):
            possible.append(v)

    if len(possible) == 1:
        return possible[0]

    raise ValueError(
        "Could not automatically identify the column variable. "
        f"Possible variables are:\n{list(ds.data_vars)}"
    )


def get_time_from_file(ds, path, mask_2d=None):
    """
    Use PRODUCT/time_utc if available.
    Fall back to filename timestamp if needed.
    """
    if "time_utc" in ds:
        t = ds["time_utc"].values
        t = np.asarray(t).squeeze()

        t = np.array([
            x.decode("utf-8") if isinstance(x, bytes) else str(x)
            for x in t.ravel()
        ])

        if mask_2d is not None:
            scanline_used = np.any(mask_2d, axis=1)
            if scanline_used.size == t.size:
                t = t[scanline_used]

        t = pd.to_datetime(t, errors="coerce", utc=True)
        t = t[~pd.isna(t)]

        if len(t) > 0:
            return t[int(len(t) // 2)]

    # fallback: parse timestamp from filename
    m = re.search(r"(\d{8}T\d{6})", Path(path).name)
    if m:
        return pd.to_datetime(m.group(1), format="%Y%m%dT%H%M%S", utc=True)

    return pd.NaT


def area_mean_s5p_one_file(
    path,
    bbox=None,
    varname=None,
    qa_min=None,
):
    """
    Compute cosine-weighted area mean for one Sentinel-5P file.

    bbox = (lon_min, lon_max, lat_min, lat_max)
    bbox = None uses the whole file domain.

    For SO2:
        varname = "sulfurdioxide_total_vertical_column"

    For NO2:
        varname = "nitrogendioxide_tropospheric_column"
    """
    ds = open_s5p_product(path)

    if varname is None:
        varname = column_variable(ds)

    data = ds[varname].squeeze()
    lat = ds["latitude"].squeeze()
    lon = ds["longitude"].squeeze()

    mask = np.isfinite(data) & np.isfinite(lat) & np.isfinite(lon)

    if bbox is not None:
        lon_min, lon_max, lat_min, lat_max = bbox

        if lon_min <= lon_max:
            lon_mask = (lon >= lon_min) & (lon <= lon_max)
        else:
            lon_mask = (lon >= lon_min) | (lon <= lon_max)

        lat_mask = (lat >= lat_min) & (lat <= lat_max)

        mask = mask & lon_mask & lat_mask

    if "qa_value" in ds and qa_min is not None:
        qa = ds["qa_value"].squeeze()

        if np.nanmax(qa.values) > 1.5:
            qa = qa * 0.01

        mask = mask & (qa >= qa_min)

    weights = np.cos(np.deg2rad(lat))
    weights = weights.where(mask)

    data_masked = data.where(mask)

    n_valid = int(np.isfinite(data_masked).sum().values)

    if n_valid == 0:
        mean_val = np.nan
    else:
        mean_val = (data_masked * weights).sum(skipna=True) / weights.sum(skipna=True)
        mean_val = float(mean_val.values)

    time = get_time_from_file(ds, path, mask_2d=np.asarray(mask))

    ds.close()

    return {
        "time": time,
        "mean": mean_val,
        "n_valid": n_valid,
        "variable": varname,
        "file": Path(path).name,
    }


def area_mean_s5p_timeseries(
    data_dir,
    pattern="*.nc4",
    bbox=None,
    varname=None,
    qa_min=None,
):
    files = sorted(Path(data_dir).glob(pattern))

    rows = []

    for f in files:
        try:
            row = area_mean_s5p_one_file(
                f,
                bbox=bbox,
                varname=varname,
                qa_min=qa_min,
            )
            rows.append(row)

        except Exception as e:
            print(f"Skipping {f.name}: {e}")

    if len(rows) == 0:
        raise RuntimeError(
            "No files were successfully processed. "
            "Check your file pattern, PRODUCT group, and variable name."
        )

    df = pd.DataFrame(rows)

    if "time" not in df.columns:
        raise RuntimeError("No time information was found in the processed files.")

    df = df.dropna(subset=["time"])
    df = df.sort_values("time").reset_index(drop=True)

    return df



def time_from_filename(path):
    """
    Parse Sentinel-5P start time from filename.
    Example:
    S5P_OFFL_L2__SO2____20230128T082608_...
    """
    m = re.search(r"(\d{8}T\d{6})", Path(path).name)
    if m is None:
        return pd.NaT

    return pd.to_datetime(m.group(1), format="%Y%m%dT%H%M%S", utc=True)


def keep_jan28_to_apr30(path, years=(2023, 2024, 2025)):
    """
    Keep files whose filename start time is between Jan 28 and Apr 30
    for the selected years.
    """
    t = time_from_filename(path)

    if pd.isna(t):
        return False

    if t.year not in years:
        return False

    mmdd = t.month * 100 + t.day

    return 128 <= mmdd <= 430

def find_s5p_files(
    root_dir,
    product="SO2",
    pattern="*.nc*",
):
    """
    Recursively find S5P files from root_dir.

    This version accepts both filename styles:

        S5P_OFFL_L2__SO2____20230128T...
        S5P_OFFL_L2_SO2_20260128T...

    and similarly for NO2.
    """
    root_dir = Path(root_dir)
    product = product.upper()

    files = sorted(root_dir.rglob(pattern))

    selected = []

    for f in files:
        name = f.name.upper()

        # Match product surrounded by underscores.
        # This catches both:
        #   L2__SO2____
        #   L2_SO2_
        #   L2__NO2____
        #   L2_NO2_
        if re.search(rf"(^|_){product}(_|$)", name):
            selected.append(f)

    return selected


def make_grid(bbox, dlat=0.05, dlon=0.05):
    """
    Make regular grid centers and bin edges.

    bbox = (lon_min, lon_max, lat_min, lat_max)
    """
    lon_min, lon_max, lat_min, lat_max = bbox

    lat_edges = np.arange(lat_min, lat_max + dlat, dlat)
    lon_edges = np.arange(lon_min, lon_max + dlon, dlon)

    lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])

    return lon_centers, lat_centers, lon_edges, lat_edges

def grid_one_s5p_file(
    path,
    bbox,
    varname=None,
    qa_min=None,
    dlat=0.05,
    dlon=0.05,
):
    """
    Bin one S5P swath file onto a regular lat/lon grid.

    Native units are preserved.
    For S5P NO2/SO2 column variables, this is usually mol m-2.
    """
    ds = open_s5p_product(path)
    try:
        if varname is None:
            varname = column_variable(ds)

        data = ds[varname].squeeze()
        lat = ds["latitude"].squeeze()
        lon = ds["longitude"].squeeze()

        lon_min, lon_max, lat_min, lat_max = bbox

        mask = (
            np.isfinite(data)
            & np.isfinite(lat)
            & np.isfinite(lon)
            & (lat >= lat_min)
            & (lat <= lat_max)
        )

        if lon_min <= lon_max:
            mask = mask & (lon >= lon_min) & (lon <= lon_max)
        else:
            mask = mask & ((lon >= lon_min) | (lon <= lon_max))

        if "qa_value" in ds and qa_min is not None:
            qa = ds["qa_value"].squeeze()

            if np.nanmax(qa.values) > 1.5:
                qa = qa * 0.01

            mask = mask & (qa >= qa_min)

        data_np = data.values
        lat_np = lat.values
        lon_np = lon.values
        mask_np = mask.values

        lon_centers, lat_centers, lon_edges, lat_edges = make_grid(
            bbox, dlat=dlat, dlon=dlon
        )

        values = data_np[mask_np].ravel()
        lats = lat_np[mask_np].ravel()
        lons = lon_np[mask_np].ravel()

        if values.size == 0:
            gridded = np.full((len(lat_centers), len(lon_centers)), np.nan)
            count = np.zeros_like(gridded)
        else:
            weighted_sum, _, _ = np.histogram2d(
                lats,
                lons,
                bins=[lat_edges, lon_edges],
                weights=values,
            )

            count, _, _ = np.histogram2d(
                lats,
                lons,
                bins=[lat_edges, lon_edges],
            )

            gridded = np.full_like(weighted_sum, np.nan, dtype=float)
            np.divide(weighted_sum, count, out=gridded, where=count > 0)

        # Use PRODUCT/time_utc through the helper, not delta_time decoding.
        time = get_time_from_file(ds, path, mask_2d=np.asarray(mask_np))
        units = data.attrs.get("units", "")
    finally:
        # Long historical runs open thousands of files.  Always release the
        # NetCDF handle, including when a malformed product raises an error.
        ds.close()

    return gridded, count, time, varname, units

def area_mean_from_grid(field, lat, lon, bbox=None):
    """
    Cosine weighted area mean from a gridded 2D field.

    field shape must be (lat, lon).
    """
    field = np.asarray(field)
    lat = np.asarray(lat)
    lon = np.asarray(lon)

    lon2d, lat2d = np.meshgrid(lon, lat)

    mask = np.isfinite(field)

    if bbox is not None:
        lon_min, lon_max, lat_min, lat_max = bbox

        mask = mask & (lat2d >= lat_min) & (lat2d <= lat_max)

        if lon_min <= lon_max:
            mask = mask & (lon2d >= lon_min) & (lon2d <= lon_max)
        else:
            mask = mask & ((lon2d >= lon_min) | (lon2d <= lon_max))

    weights = np.cos(np.deg2rad(lat2d))
    weights = np.where(mask, weights, np.nan)

    if np.isfinite(field[mask]).sum() == 0:
        return np.nan

    return np.nansum(field * weights) / np.nansum(weights)

def average_s5p_period(
    root_dir,
    product="SO2",
    bbox=(54, 59, 24, 29),
    qa_min=None,
    dlat=0.05,
    dlon=0.05,
    progress_interval=25,
):
    """
    Average all matching S5P files recursively.

    Assumes all files inside root_dir are already from the target period,
    for example 01/28 to 04/30 UTC.

    Returns
    -------
    ds_mean : xarray.Dataset
        Multi-file mean map.

    df_ts : pandas.DataFrame
        Per-file area mean time series.

    ds_stack : xarray.Dataset
        Gridded field for each file.
    """
    files = find_s5p_files(
        root_dir=root_dir,
        product=product,
        pattern="*.nc*",
    )

    if len(files) == 0:
        raise RuntimeError("No matching files found.")

    total_files = len(files)
    started_at = perf_counter()
    skipped = 0
    print(
        f"[{product}] Found {total_files:,} files. Starting processing...",
        flush=True,
    )

    lon, lat, lon_edges, lat_edges = make_grid(bbox, dlat=dlat, dlon=dlon)

    fields = []
    counts = []
    times = []
    rows = []

    varname_used = None
    units_used = ""

    for file_number, f in enumerate(files, start=1):
        try:
            field, count, time, varname, units = grid_one_s5p_file(
                f,
                bbox=bbox,
                varname=None,
                qa_min=qa_min,
                dlat=dlat,
                dlon=dlon,
            )

            varname_used = varname
            units_used = units

            mean_value = area_mean_from_grid(field, lat, lon, bbox=bbox)

            fields.append(field)
            counts.append(count)
            times.append(time)

            rows.append(
                {
                    "time": time,
                    "mean": mean_value,
                    "n_grid_valid": int(np.isfinite(field).sum()),
                    "n_pixel_valid": int(np.nansum(count)),
                    "file": f.name,
                    "variable": varname,
                    "units": units,
                }
            )

        except Exception as e:
            skipped += 1
            print(f"Skipping {f.name}: {e}")

        if (
            progress_interval
            and (file_number % progress_interval == 0 or file_number == total_files)
        ):
            elapsed = perf_counter() - started_at
            rate = file_number / elapsed if elapsed else 0.0
            remaining = total_files - file_number
            eta_seconds = remaining / rate if rate else 0.0
            eta_minutes, eta_remainder = divmod(int(eta_seconds), 60)
            eta_hours, eta_minutes = divmod(eta_minutes, 60)
            if eta_hours:
                eta = f"{eta_hours:d}h {eta_minutes:02d}m"
            else:
                eta = f"{eta_minutes:d}m {eta_remainder:02d}s"

            print(
                f"[{product}] {file_number:,}/{total_files:,} "
                f"({100 * file_number / total_files:5.1f}%) | "
                f"{rate:.2f} files/s | ETA {eta} | "
                f"successful {len(fields):,} | skipped {skipped:,}",
                flush=True,
            )

    if len(fields) == 0:
        raise RuntimeError("No files were successfully processed.")

    fields = np.stack(fields, axis=0)
    counts = np.stack(counts, axis=0)

    times = pd.to_datetime(times, utc=True)

    ds_stack = xr.Dataset(
        data_vars={
            "column": (("time", "lat", "lon"), fields),
            "count": (("time", "lat", "lon"), counts),
        },
        coords={
            "time": times,
            "lat": lat,
            "lon": lon,
        },
        attrs={
            "product": product,
            "source_variable": varname_used,
            "qa_min": qa_min,
            "bbox": str(bbox),
            "units": units_used,
        },
    )

    ds_stack["column"].attrs["units"] = units_used
    ds_stack["count"].attrs["description"] = "Number of valid S5P pixels in each grid cell"

    mean_map = ds_stack["column"].mean("time", skipna=True)
    valid_obs_count = np.isfinite(ds_stack["column"]).sum("time")

    ds_mean = xr.Dataset(
        data_vars={
            "mean_column": mean_map,
            "n_observations": valid_obs_count,
        },
        coords={
            "lat": lat,
            "lon": lon,
        },
        attrs=ds_stack.attrs,
    )

    ds_mean["mean_column"].attrs["units"] = units_used
    ds_mean["n_observations"].attrs["description"] = (
        "Number of gridded overpasses contributing to each grid cell"
    )

    df_ts = pd.DataFrame(rows)
    df_ts = df_ts.dropna(subset=["time"])
    df_ts = df_ts.sort_values("time").reset_index(drop=True)

    return ds_mean, df_ts, ds_stack
