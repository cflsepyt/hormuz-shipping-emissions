"""Plot the column-density and estimated-emission figures side by side.

This produces Fig. 1 and SI Table S5. The left column reproduces
``plot_figure1_3panels_with_ratio.py``; the right column reproduces
``plot_emission_rates.py``.  The source
scripts retain ownership of data loading and calculations, while this script
only defines the combined six-panel layout.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
COLUMN_SCRIPT = HERE / "plot_figure1_3panels_with_ratio.py"
EMISSION_SCRIPT = HERE / "plot_emission_rates.py"

sys.path.insert(0, str(HERE.parent))
import config  # noqa: E402

OUT_PNG = config.FIG_DIR / "Figure1_combined_6panels.png"
OUT_REGRESSION_CSV = config.TABLE_DIR / "TableS5_emission_regression_coefficients.csv"


def load_source_module(module_name, path):
    """Load one source plotting script without running its ``main`` function."""
    if not path.is_file():
        raise FileNotFoundError(f"Source plotting script not found: {path}")

    spec = spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create an import specification for {path}")

    module = module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def add_panel(ax, source, df, title, ylabel, panel_label):
    """Use a source script's panel renderer, replacing its local legend by r."""
    source.plot_panel(ax, df, title, ylabel, panel_label)

    # The source renderers use a one-entry legend for the linear-fit r value.
    # In the combined figure that information is more compact as an annotation,
    # leaving Season and Year as the only figure-level legends.
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()

    fit = source.linfit(df["mean_ship"], df["mean_gas"])
    if fit is not None:
        _, _, r = fit
        ax.text(
            0.97,
            0.95,
            rf"Linear fit: $r = {r:.2f}$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
        )


def load_column_data(source):
    """Load the three datasets used by the left-column source figure."""
    print("Loading data for the column-density panels ...")
    ship_daily = source.load_ship_daily()
    omi = source.seasonal_merge(ship_daily, source.load_omi_so2_daily(), "omi_so2")
    no2 = source.seasonal_merge(ship_daily, source.load_tropomi_daily("NO2"), "no2")
    so2 = source.seasonal_merge(ship_daily, source.load_tropomi_daily("SO2"), "so2")
    source.print_ratios(ship_daily, omi, no2, so2)
    return omi, no2, so2


def load_emission_data(source):
    """Load the three datasets used by the right-column source figure."""
    print("Loading data for the estimated-emission panels ...")
    ship_daily = source.load_ship_daily()
    tau = source.load_lifetimes()
    omi = source.seasonal_merge(
        ship_daily, source.omi_total_emissions(tau), "omi_so2"
    )
    no2 = source.seasonal_merge(
        ship_daily, source.satellite_total_emissions("NO2", tau), "no2"
    )
    so2 = source.seasonal_merge(
        ship_daily, source.satellite_total_emissions("SO2", tau), "so2"
    )
    return omi, no2, so2


def ols_with_standard_errors(x, y):
    """Ordinary least squares E = a * N + b with classical standard errors.

    Uses the same finite-value filtering as the source ``linfit`` so the
    coefficients match the fit line drawn in the right-column panels.
    Returns a dict, or None when fewer than 3 valid points remain.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3 or np.std(x) == 0:
        return None

    x_mean = x.mean()
    sxx = np.sum((x - x_mean) ** 2)
    a = np.sum((x - x_mean) * (y - y.mean())) / sxx
    b = y.mean() - a * x_mean

    residuals = y - (a * x + b)
    dof = n - 2
    s2 = np.sum(residuals**2) / dof  # residual variance
    a_se = np.sqrt(s2 / sxx)
    b_se = np.sqrt(s2 * (1.0 / n + x_mean**2 / sxx))
    r = np.corrcoef(x, y)[0, 1] if np.std(y) > 0 else np.nan

    return {"a": a, "a_se": a_se, "b": b, "b_se": b_se, "r": r, "n": n}


def write_emission_regressions(source, datasets, out_csv):
    """Fit E = a * N + b for each right-column species and write a CSV.

    ``datasets`` maps a species label to the seasonal-merge DataFrame, where
    ``mean_ship`` is the seasonal-mean ship count N and ``mean_gas`` the
    seasonal-mean emission rate E in mol/s.
    """
    fields = [
        "species",
        "a_mol_s_per_ship",
        "a_se",
        "b_mol_s",
        "b_se",
        "r",
        "n_seasons",
    ]
    rows = []
    for species, df in datasets.items():
        fit = ols_with_standard_errors(df["mean_ship"], df["mean_gas"])
        if fit is None:
            print(f"WARNING: too few valid seasons to fit {species}")
            rows.append({"species": species, "n_seasons": len(df)})
            continue

        # Consistency check against the fit line drawn by the source script.
        reference = source.linfit(df["mean_ship"], df["mean_gas"])
        if reference is not None and not np.allclose(
            (fit["a"], fit["b"]), reference[:2], rtol=1e-6, atol=0.0
        ):
            raise RuntimeError(f"Regression mismatch with source linfit for {species}")

        rows.append(
            {
                "species": species,
                "a_mol_s_per_ship": f"{fit['a']:.6g}",
                "a_se": f"{fit['a_se']:.6g}",
                "b_mol_s": f"{fit['b']:.6g}",
                "b_se": f"{fit['b_se']:.6g}",
                "r": f"{fit['r']:.4f}",
                "n_seasons": fit["n"],
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {out_csv}")


def add_figure_legends(fig, source):
    """Place the shared season and year legends in the outer right margin."""
    season_handles = [
        mpatches.Patch(color=color, label=season)
        for season, color in source.SEASON_COLORS.items()
    ]
    year_handles = [
        mlines.Line2D(
            [],
            [],
            marker=marker,
            color="0.35",
            linestyle="None",
            markersize=8,
            label=str(year),
        )
        for year, marker in source.YEAR_MARKERS.items()
    ]

    fig.legend(
        handles=season_handles,
        title="Season",
        loc="center left",
        bbox_to_anchor=(0.85, 0.62),
        frameon=True,
        fontsize=9,
        title_fontsize=10,
    )
    fig.legend(
        handles=year_handles,
        title="Year",
        loc="center left",
        bbox_to_anchor=(0.85, 0.38),
        frameon=True,
        fontsize=9,
        title_fontsize=10,
    )


def main():
    columns = load_source_module("figure1_column_source", COLUMN_SCRIPT)
    emissions = load_source_module("figure1_emission_source", EMISSION_SCRIPT)

    column_omi, column_no2, column_so2 = load_column_data(columns)
    emission_omi, emission_no2, emission_so2 = load_emission_data(emissions)

    # Analysis #2: regression coefficients for the right-column panels,
    # labelled by species rather than panel letter.
    write_emission_regressions(
        emissions,
        {
            "NOx (TROPOMI NO2)": emission_no2,
            "SOx (OMI SO2)": emission_omi,
            "SOx (TROPOMI SO2)": emission_so2,
        },
        OUT_REGRESSION_CSV,
    )

    fig, axs = plt.subplots(3, 2, figsize=(16, 9), sharex="col")

    # Panel letters follow the conventional row-major order.
    add_panel(
        axs[0, 0],
        columns,
        column_no2,
        "TROPOMI NO$_2$",
        r"[$\times 10^{16}$ molec cm$^{-2}$]",
        "a",
    )
    add_panel(
        axs[0, 1],
        emissions,
        emission_no2,
        "TROPOMI NO$_2$ estimated NO$_x$",
        r"[mol s$^{-1}$]",
        "b",
    )
    add_panel(
        axs[1, 0],
        columns,
        column_omi,
        "OMI SO$_2$",
        "[DU]",
        "c",
    )
    add_panel(
        axs[1, 1],
        emissions,
        emission_omi,
        "OMI SO$_2$ estimated SO$_x$",
        r"[mol s$^{-1}$]",
        "d",
    )
    add_panel(
        axs[2, 0],
        columns,
        column_so2,
        "TROPOMI SO$_2$",
        r"[$\times 10^{16}$ molec cm$^{-2}$]",
        "e",
    )
    add_panel(
        axs[2, 1],
        emissions,
        emission_so2,
        "TROPOMI SO$_2$ estimated SO$_x$",
        r"[mol s$^{-1}$]",
        "f",
    )

    xlabel = "Ship number (daily vessel count summed over ocean domain)"
    axs[2, 0].set_xlabel(xlabel, fontsize=11)
    axs[2, 1].set_xlabel(xlabel, fontsize=11)

    add_figure_legends(fig, columns)
    fig.subplots_adjust(
        left=0.08,
        right=0.83,
        top=0.96,
        bottom=0.08,
        wspace=0.15,
        hspace=0.24,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
