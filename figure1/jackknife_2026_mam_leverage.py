"""Leave-one-out leverage test for the Figure 1 right-column slope ratios."""

from pathlib import Path

import numpy as np
import pandas as pd

from bootstrap_slope_ratios import (
    N_EXPECTED,
    build_aligned_table,
    ratios,
    slopes,
)
from plot_figure1_6panels import (
    EMISSION_SCRIPT,
    load_emission_data,
    load_source_module,
)
import config  # repository root is put on sys.path by plot_figure1_6panels


TARGET_YEAR = 2026
TARGET_SEASON = "MAM"
SUMMARY_CSV = config.TABLE_DIR / "Figure1_2026_MAM_jackknife_summary.csv"
DETAIL_CSV = config.TABLE_DIR / "Figure1_leave_one_out_jackknife.csv"

SLOPE_COLUMNS = {
    "a_NOx": "nox_tropomi",
    "a_OMI_SOx": "sox_omi",
    "a_TROPOMI_SOx": "sox_tropomi",
}
RATIO_NAMES = ("R_OMI", "R_TROPOMI")


def fit_metrics(source, table, indices):
    """Fit the three source regressions and return their slopes and ratios."""
    fitted_slopes = slopes(source, table, indices)
    if fitted_slopes is None:
        raise RuntimeError("Regression sample has zero vessel-count variance.")

    result = {
        output_name: fitted_slopes[source_name]
        for output_name, source_name in SLOPE_COLUMNS.items()
    }
    result.update(ratios(fitted_slopes))
    return result


def comparison_table(full, without_target):
    rows = []
    for metric in (*SLOPE_COLUMNS, *RATIO_NAMES):
        change = without_target[metric] - full[metric]
        percent = np.nan if full[metric] == 0 else 100.0 * change / full[metric]
        rows.append(
            {
                "metric": metric,
                "with_2026_MAM": full[metric],
                "without_2026_MAM": without_target[metric],
                "change_without_minus_with": change,
                "absolute_change": abs(change),
                "percentage_change": percent,
            }
        )
    return pd.DataFrame(rows)


def leave_one_out_table(source, table, full):
    all_indices = np.arange(len(table))
    records = []
    for omitted, row in table.iterrows():
        fitted = fit_metrics(source, table, np.delete(all_indices, omitted))
        records.append(
            {
                "omitted_row": omitted,
                "omitted_year": int(row["year"]),
                "omitted_season": row["season"],
                "omitted_vessel_count": row["vessel_count"],
                "omitted_NOx": row["nox_tropomi"],
                "omitted_OMI_SOx": row["sox_omi"],
                "omitted_TROPOMI_SOx": row["sox_tropomi"],
                **fitted,
            }
        )

    detail = pd.DataFrame(records)
    for ratio_name in RATIO_NAMES:
        effect = f"absolute_effect_{ratio_name}"
        rank = f"leverage_rank_{ratio_name}"
        detail[effect] = (detail[ratio_name] - full[ratio_name]).abs()
        detail[rank] = detail[effect].rank(method="min", ascending=False).astype(int)
    return detail


def print_fit(label, values, n_rows):
    print(f"\n{label} (n={n_rows})")
    print("  Slopes [mol s^-1 per vessel]")
    for name in SLOPE_COLUMNS:
        print(f"    {name:16s} = {values[name]:.6g}")
    print("  Slope ratios")
    for name in RATIO_NAMES:
        print(f"    {name:16s} = {values[name]:.6g}")


def print_leverage_ranks(detail):
    target = detail[
        (detail["omitted_year"] == TARGET_YEAR)
        & (detail["omitted_season"] == TARGET_SEASON)
    ].iloc[0]

    print("\nLeave-one-out leverage ranks (1 = largest absolute effect)")
    for ratio_name in RATIO_NAMES:
        effect = f"absolute_effect_{ratio_name}"
        rank = f"leverage_rank_{ratio_name}"
        leaders = detail[detail[rank] == 1]
        leader_names = ", ".join(
            f"{int(row.omitted_year)} {row.omitted_season}"
            for row in leaders.itertuples()
        )
        is_largest = int(target[rank]) == 1
        print(
            f"  {ratio_name}: 2026 MAM rank {int(target[rank])}/{len(detail)}, "
            f"|effect|={target[effect]:.6g}; largest={leader_names}; "
            f"2026 MAM largest: {'YES' if is_largest else 'NO'}"
        )


def main():
    source = load_source_module("figure1_emission_source", EMISSION_SCRIPT)
    omi, no2, so2 = load_emission_data(source)
    table = build_aligned_table(omi, no2, so2)

    if len(table) != N_EXPECTED:
        raise SystemExit(
            f"ERROR: expected {N_EXPECTED} matched season-year rows, found {len(table)}."
        )

    target = table.index[
        (table["year"] == TARGET_YEAR) & (table["season"] == TARGET_SEASON)
    ].to_numpy()
    if len(target) != 1:
        raise SystemExit(
            f"ERROR: expected exactly one {TARGET_YEAR} {TARGET_SEASON} row, "
            f"found {len(target)}."
        )

    all_indices = np.arange(len(table))
    kept_indices = np.delete(all_indices, target[0])
    full = fit_metrics(source, table, all_indices)
    without_target = fit_metrics(source, table, kept_indices)

    summary = comparison_table(full, without_target)
    detail = leave_one_out_table(source, table, full)
    if len(detail) != N_EXPECTED:
        raise RuntimeError(f"Expected {N_EXPECTED} jackknife fits, found {len(detail)}.")

    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_CSV, index=False, float_format="%.8g")
    detail.to_csv(DETAIL_CSV, index=False, float_format="%.8g")

    print_fit("Full data (includes 2026 MAM)", full, len(table))
    print_fit("Without 2026 MAM", without_target, len(kept_indices))
    print("\nRatio changes after removing 2026 MAM")
    for row in summary[summary["metric"].isin(RATIO_NAMES)].itertuples():
        print(
            f"  {row.metric}: change={row.change_without_minus_with:+.6g}, "
            f"absolute={row.absolute_change:.6g}, percent={row.percentage_change:+.3f}%"
        )
    print_leverage_ranks(detail)
    print(f"\nSaved summary: {SUMMARY_CSV}")
    print(f"Saved leave-one-out detail: {DETAIL_CSV}")


if __name__ == "__main__":
    main()
