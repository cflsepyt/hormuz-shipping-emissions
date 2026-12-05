# Code for "The impact of the Iranian-US war on atmospheric composition over the Persian Gulf"

Analysis and plotting code for the main-text figure (Fig. 1) and the
supplementary figures and tables (Figs. S1–S8, Tables S3–S6) of

> Yang, J., Wu, H. C., Wang, H., Shen, Z., Liao, T., Li, Y., and Wennberg, P. O.
> *The impact of the Iranian-US war on atmospheric composition over the Persian Gulf.*
> (in review)

The study domain is the ocean area of the Persian Gulf and Gulf of Oman,
22–30°N, 46–65°E. The comparison domain for Fig. S8 is the Strait of Malacca,
2°S–9°N, 94–107°E.

## Repository layout

```
config.py                  all input/output paths and the two bounding boxes
environment.yml            conda environment (Python 3.11)

preprocessing/
  s5p_utils.py             TROPOMI L2 reading, QA filtering and gridding helpers
  tropomi_grid_hormuz.py   daily 0.05° TROPOMI NO2/SO2 stacks, Hormuz domain
  tropomi_grid_malacca.py  daily 0.05° TROPOMI NO2 stack, Malacca domain

figure1/
  plot_figure1_6panels.py              Fig. 1 and Table S5 (main entry point)
  plot_figure1_3panels_with_ratio.py   left column of Fig. 1 (loaded by the above)
  plot_emission_rates.py               right column of Fig. 1 (loaded by the above)
  bootstrap_slope_ratios.py            bootstrap intervals on the slope ratios (SI S5)
  jackknife_2026_mam_leverage.py       leave-one-out / 2026 MAM leverage test (SI S5)
  diagnose_figure1_daily_variability.py  Table S6 (SI S8)

supplementary/
  anomaly_uncertainty.py               block-bootstrap CIs for monthly anomalies (SI S7)
  plot_ship_activity_ocean_only.py     Fig. S1
  plot_no2_so2_ocean_only.py           Figs. S2 and S3
  plot_omi_so2_ocean_only.py           Fig. S4
  plot_no2_so2_anom_map.py             Figs. S5 and S6, Table S4 (TROPOMI rows)
  plot_omi_so2_anom_map.py             Fig. S7, Table S4 (OMI rows)
  plot_monthly_no2_heatmap.py          Fig. S8 and Table S3
```

The scripts in `figure1/` import each other and must stay in the same folder.

## Figure and table index

| Item | Script | Output (under `output/`) |
|---|---|---|
| Fig. 1 | `figure1/plot_figure1_6panels.py` | `figures/Figure1_combined_6panels.png` |
| Fig. S1 | `supplementary/plot_ship_activity_ocean_only.py` | `figures/ship_activity_2026_vs_2022_2025_vessel_count_ocean_only_*.png` |
| Fig. S2, S3 | `supplementary/plot_no2_so2_ocean_only.py` | `figures/{NO2,SO2}_2026_vs_2022_2025_timeseries_ocean_only_*.png` |
| Fig. S4 | `supplementary/plot_omi_so2_ocean_only.py` | `figures/OMI_SO2_2026_vs_2022_2025_timeseries_ocean_only_*.png` |
| Fig. S5, S6 | `supplementary/plot_no2_so2_anom_map.py` | `figures/{NO2,SO2}_monthly_spatial_anomaly_*.png` |
| Fig. S7 | `supplementary/plot_omi_so2_anom_map.py` | `figures/OMI_SO2_ocean_only_monthly_spatial_anomaly_*.png` |
| Fig. S8 | `supplementary/plot_monthly_no2_heatmap.py` | `figures/TROPOMI_NO2_monthly_ocean_only_Malacca_Hormuz.png` |
| Table S3 | `supplementary/plot_monthly_no2_heatmap.py` | `tables/TableS3_TROPOMI_NO2_monthly_ocean_only_Malacca_Hormuz.csv` |
| Table S4 | `supplementary/plot_no2_so2_anom_map.py`, `plot_omi_so2_anom_map.py` | monthly means and 95% CIs in the panel titles |
| Table S5 | `figure1/plot_figure1_6panels.py` | `tables/TableS5_emission_regression_coefficients.csv` |
| Table S6 | `figure1/diagnose_figure1_daily_variability.py` | `tables/TableS6_daily_variability_by_season.csv` |
| SI S5 bootstrap | `figure1/bootstrap_slope_ratios.py` | `tables/Figure1_slope_ratio_bootstrap.csv` |
| SI S5 leverage | `figure1/jackknife_2026_mam_leverage.py` | `tables/Figure1_2026_MAM_jackknife_summary.csv`, `tables/Figure1_leave_one_out_jackknife.csv` |

## Input data

The input data are not redistributed here. Download them from the sources below
and arrange them under `input_data/` (or set the environment variable
`HORMUZ_DATA_DIR` to another folder with the same layout):

```
input_data/
  tropomi/NO2/<year>/S5P_*_L2__NO2____*.nc4          2018–2026, Hormuz box
  tropomi/SO2/<year>/S5P_*_L2__SO2____*.nc4          2022–2026, Hormuz box
  tropomi_malacca/NO2/<year>/S5P_*_L2__NO2____*.nc4  2018–2025, Malacca box
  omi_so2/so2_YYYYMM.csv                             columns: lat, lon, date, value (DU)
  ship_activity/presence_daily_*.csv                 columns: lat, lon, date, vessel_count
  geoschem/GEOSChem.SpeciesConc.*_0000z.nc4          GEOS-Chem 2022–2026 simulation
  ceds/NO-em-anthro_CMIP_CEDS_2023.nc
  ceds/SO2-em-anthro_CMIP_CEDS_2023.nc
  natural_earth/ne_50m_admin_0_countries.shp         (with its .shx/.dbf/.prj)
```

| Dataset | Source |
|---|---|
| TROPOMI NO2 L2 (S5P_L2__NO2___) | van Geffen et al. (2020); NASA GES DISC. Files were spatially subset to the study boxes at download. |
| TROPOMI SO2 L2 (S5P_L2__SO2___) | Theys et al. (2017); NASA GES DISC. |
| OMI SO2 PBL (PCA algorithm) | Li et al. (2013, 2020); NASA GES DISC. Daily values on a regular grid, stored as monthly CSV files. |
| Vessel activity (AIS) | MarineTraffic, https://www.marinetraffic.com/en/ais/home/centerx:55.6/centery:26.3/zoom:7. Daily vessel presence derived from Automatic Identification System records. |
| GEOS-Chem output | GEOS-Chem simulation for 2022–2026 performed for this study (H. Wang). |
| CEDS 2023 anthropogenic emissions | Hoesly et al. (2018); McDuffie et al. (2020). Community Emissions Data System, CMIP format, 0.5°, monthly. |
| Country borders | Natural Earth 1:50m Admin 0 – Countries, https://www.naturalearthdata.com |

The SI ocean masks are built from the Natural Earth land polygons that Cartopy
downloads automatically on first use.

## Running

```bash
conda env create -f environment.yml
conda activate hormuz-shipping
```

1. **Grid TROPOMI** (hours per stack; writes to `intermediate/`):

   ```bash
   python preprocessing/tropomi_grid_hormuz.py --product NO2 --start-year 2022 --end-year 2026 --no-year-suffix
   python preprocessing/tropomi_grid_hormuz.py --product SO2 --start-year 2022 --end-year 2026 --no-year-suffix
   python preprocessing/tropomi_grid_hormuz.py --product NO2 --start-year 2018 --end-year 2022
   python preprocessing/tropomi_grid_malacca.py
   ```

2. **Fig. 1 and its statistics:**

   ```bash
   python figure1/plot_figure1_6panels.py
   python figure1/bootstrap_slope_ratios.py
   python figure1/jackknife_2026_mam_leverage.py
   python figure1/diagnose_figure1_daily_variability.py
   ```

3. **Supplementary figures** (each script runs on its own):

   ```bash
   python supplementary/plot_ship_activity_ocean_only.py
   python supplementary/plot_no2_so2_ocean_only.py
   python supplementary/plot_omi_so2_ocean_only.py
   python supplementary/plot_no2_so2_anom_map.py
   python supplementary/plot_omi_so2_anom_map.py
   python supplementary/plot_monthly_no2_heatmap.py
   ```

Scripts can be run from any working directory; all paths come from `config.py`.

## License

MIT; see `LICENSE`.

## Contact

Jiani Yang (yjn@caltech.edu) and Paul O. Wennberg (wennberg@caltech.edu).
