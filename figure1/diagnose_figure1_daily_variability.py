"""Summarize the daily variability behind Figure 1 error bars.

This script reuses the loaders in the two source modules used by
``plot_figure1_6panels.py``.  For every product, season, and season-year it
writes the number of finite daily values and their sample standard deviation.
The plotted error bar (standard error of the seasonal mean) is also included
to make it easier to diagnose unusually large error bars such as 2025 SON.

Run from the directory containing the Figure 1 scripts:

    python diagnose_figure1_daily_variability.py

Output:
    figures/Figure1_daily_variability_by_season.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

import plot_figure1_6panels as figure
import config  # repository root is put on sys.path by plot_figure1_6panels


OUT_CSV = config.TABLE_DIR / "TableS6_daily_variability_by_season.csv"
SEASON_ORDER = ["DJF", "MAM", "JJA", "SON"]


def finite_daily_values(daily, value_column, product):
    """Return one finite value per date, matching the source daily series."""
    required = {"date", value_column}
    missing = required.difference(daily.columns)
    if missing:
        raise KeyError(f"{product}: missing columns {sorted(missing)}")

    values = daily.loc[:, ["date", value_column]].copy()
    values["date"] = pd.to_datetime(values["date"], errors="coerce")
    values[value_column] = pd.to_numeric(values[value_column], errors="coerce")
    values = values[
        values["date"].notna() & np.isfinite(values[value_column].to_numpy())
    ].copy()

    duplicate_dates = values["date"].duplicated(keep=False)
    if duplicate_dates.any():
        examples = (
            values.loc[duplicate_dates, "date"]
            .dt.strftime("%Y-%m-%d")
            .drop_duplicates()
            .head(5)
            .tolist()
        )
        raise ValueError(
            f"{product}: expected one daily value per date; duplicate dates "
            f"include {examples}"
        )

    return values


def seasonal_valid_day_counts(source, daily, value_column, product):
    """Calculate n and sample standard deviation for each season-year."""
    values = finite_daily_values(daily, value_column, product)
    values = source.add_season(values)

    return (
        values.groupby(["season", "season_year"])[value_column]
        .agg(n_valid_days="count", daily_std="std")
        .reset_index()
    )


def summarize_product(
    source,
    ship_daily,
    product_daily,
    value_column,
    product,
    quantity,
    units,
):
    """Build the season-year diagnostic table for one plotted y-product."""
    result = seasonal_valid_day_counts(
        source, product_daily, value_column, product
    )
    ship = seasonal_valid_day_counts(
        source, ship_daily, "ship_count", "Ship count"
    ).rename(
        columns={
            "n_valid_days": "ship_n_valid_days",
            "daily_std": "ship_daily_std",
        }
    )

    result = result.merge(
        ship,
        on=["season", "season_year"],
        how="left",
        validate="one_to_one",
    )
    result.insert(0, "quantity", quantity)
    result.insert(1, "product", product)
    result.insert(2, "units", units)

    # Figure 1 draws +/-1 standard error of the seasonal daily mean.
    result["error_bar_sem"] = result["daily_std"] / np.sqrt(
        result["n_valid_days"]
    )
    result["ship_error_bar_sem"] = result["ship_daily_std"] / np.sqrt(
        result["ship_n_valid_days"]
    )
    result["minimum_days_required"] = source.MIN_DAYS
    result["included_in_figure"] = (
        (result["n_valid_days"] >= source.MIN_DAYS)
        & (result["ship_n_valid_days"] >= source.MIN_DAYS)
    )
    return result


def main():
    columns = figure.load_source_module(
        "figure1_column_variability_source", figure.COLUMN_SCRIPT
    )
    emissions = figure.load_source_module(
        "figure1_emission_variability_source", figure.EMISSION_SCRIPT
    )

    print("Loading daily column-density products ...")
    column_ship = columns.load_ship_daily()
    column_products = [
        (
            columns.load_tropomi_daily("NO2"),
            "no2",
            "TROPOMI NO2",
            "1e16 molecules cm-2",
        ),
        (
            columns.load_omi_so2_daily(),
            "omi_so2",
            "OMI SO2",
            "DU",
        ),
        (
            columns.load_tropomi_daily("SO2"),
            "so2",
            "TROPOMI SO2",
            "1e16 molecules cm-2",
        ),
    ]

    print("Loading daily estimated-emission products ...")
    emission_ship = emissions.load_ship_daily()
    tau = emissions.load_lifetimes()
    emission_products = [
        (
            emissions.satellite_total_emissions("NO2", tau),
            "no2",
            "TROPOMI NO2",
            "mol s-1",
        ),
        (
            emissions.omi_total_emissions(tau),
            "omi_so2",
            "OMI SO2",
            "mol s-1",
        ),
        (
            emissions.satellite_total_emissions("SO2", tau),
            "so2",
            "TROPOMI SO2",
            "mol s-1",
        ),
    ]

    tables = []
    for daily, value_column, product, units in column_products:
        tables.append(
            summarize_product(
                columns,
                column_ship,
                daily,
                value_column,
                product,
                "column_density",
                units,
            )
        )

    for daily, value_column, product, units in emission_products:
        tables.append(
            summarize_product(
                emissions,
                emission_ship,
                daily,
                value_column,
                product,
                "estimated_emission_rate",
                units,
            )
        )

    output = pd.concat(tables, ignore_index=True)
    output["season"] = pd.Categorical(
        output["season"], categories=SEASON_ORDER, ordered=True
    )
    output = output.sort_values(
        ["quantity", "product", "season_year", "season"]
    ).reset_index(drop=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUT_CSV, index=False, float_format="%.10g")
    print(f"Saved: {OUT_CSV}")


if __name__ == "__main__":
    main()
