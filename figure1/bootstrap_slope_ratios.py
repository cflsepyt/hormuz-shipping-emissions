"""Paired bootstrap uncertainty for the Figure 1 right-column slope ratios.

R_OMI     = a_NOx / a_OMI_SOx
R_TROPOMI = a_NOx / a_TROPOMI_SOx

where a is the slope of E = a * N + b (E in mol/s, N = seasonal-mean vessel
count).  Data loading, seasonal aggregation, filtering and the regression
itself (``linfit``, np.polyfit with intercept) are reused from
``plot_emission_rates.py`` via the loaders in ``plot_figure1_6panels.py``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from plot_figure1_6panels import EMISSION_SCRIPT, load_emission_data, load_source_module
import config  # repository root is put on sys.path by plot_figure1_6panels

N_EXPECTED = 19
N_ITER = 10_000
SEED = 20260226
MANUSCRIPT = {"R_OMI": 3.5, "R_TROPOMI": 1.1}
OUT_CSV = config.TABLE_DIR / "Figure1_slope_ratio_bootstrap.csv"

# NOx (TROPOMI NO2), SOx (OMI SO2), SOx (TROPOMI SO2)
SPECIES = ("nox_tropomi", "sox_omi", "sox_tropomi")


def build_aligned_table(omi, no2, so2):
    """One row per season-year: year, season, vessel count, three emissions."""
    keys = ["season_year", "season"]
    parts = {"nox_tropomi": no2, "sox_omi": omi, "sox_tropomi": so2}

    table = None
    for name, df in parts.items():
        sub = df[keys + ["mean_ship", "mean_gas"]].rename(
            columns={"mean_ship": f"ship_{name}", "mean_gas": name}
        )
        table = sub if table is None else table.merge(sub, on=keys, how="inner")

    # Vessel count comes from the same ship record in every merge; confirm it.
    # Columns can arrive as object dtype from the source merges; force float.
    ship_cols = [f"ship_{name}" for name in parts]
    table[ship_cols + list(parts)] = table[ship_cols + list(parts)].astype(float)
    if not np.isfinite(table[ship_cols + list(parts)].to_numpy()).all():
        raise RuntimeError("Aligned seasonal table contains non-finite values.")
    ship = table[ship_cols].to_numpy()
    if not np.allclose(ship, ship[:, [0]]):
        raise RuntimeError("Vessel counts differ between the three seasonal merges.")

    table = table.rename(columns={ship_cols[0]: "vessel_count"}).drop(columns=ship_cols[1:])
    table = table.rename(columns={"season_year": "year"})
    return table.sort_values(["year", "season"]).reset_index(drop=True)


def slopes(source, table, idx):
    """Slope of each species regression on the same sampled rows ``idx``."""
    x = table["vessel_count"].to_numpy()[idx]
    if np.std(x) == 0:
        return None
    out = {}
    for name in SPECIES:
        fit = source.linfit(x, table[name].to_numpy()[idx])
        if fit is None:
            raise RuntimeError(
                f"Source linfit rejected a sample with nonzero vessel-count variance: {name}"
            )
        out[name] = fit[0]
    return out


def ratios(s):
    return {
        "R_OMI": s["nox_tropomi"] / s["sox_omi"],
        "R_TROPOMI": s["nox_tropomi"] / s["sox_tropomi"],
    }


def main():
    source = load_source_module("figure1_emission_source", EMISSION_SCRIPT)
    omi, no2, so2 = load_emission_data(source)
    table = build_aligned_table(omi, no2, so2)

    with pd.option_context("display.width", 140, "display.max_columns", None):
        print("\nAligned seasonal table (E in mol/s):")
        print(table.to_string(index=False))
    if len(table) != N_EXPECTED:
        raise SystemExit(
            f"ERROR: expected {N_EXPECTED} matched season-year rows, found {len(table)}."
        )

    n = len(table)
    full_slopes = slopes(source, table, np.arange(n))
    if full_slopes is None:
        raise RuntimeError("Full sample has zero vessel-count variance.")
    full = ratios(full_slopes)

    rng = np.random.default_rng(SEED)
    samples = {name: [] for name in full}
    skipped = 0
    for _ in range(N_ITER):
        idx = rng.integers(0, n, size=n)
        s = slopes(source, table, idx)  # one paired row sample for all regressions
        if s is None:
            skipped += 1
            continue
        for name, value in ratios(s).items():
            samples[name].append(value)

    rows = []
    print(
        f"\nPaired bootstrap: {N_ITER} iterations, seed {SEED}, "
        f"{skipped} skipped (zero vessel-count variance)"
    )
    for name, est in full.items():
        lo, hi = np.percentile(samples[name], [2.5, 97.5])
        n_valid = len(samples[name])
        print(
            f"  {name:10s} full-sample = {est:.3f}  95% CI [{lo:.3f}, {hi:.3f}]"
            f"  (manuscript {MANUSCRIPT[name]}; difference {est - MANUSCRIPT[name]:+.3f})"
        )
        rows.append(
            {
                "ratio_name": name,
                "full_sample_estimate": est,
                "lower_95_bound": lo,
                "upper_95_bound": hi,
                "valid_iterations": n_valid,
                "skipped_iterations": skipped,
            }
        )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, float_format="%.6g")
    print(f"Saved: {OUT_CSV}")


if __name__ == "__main__":
    main()
