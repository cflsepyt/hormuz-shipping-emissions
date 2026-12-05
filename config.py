"""Paths and study-region settings shared by every script in this repository.

Point DATA_DIR at the folder that holds the input data described in README.md,
either by editing the default below or by setting the HORMUZ_DATA_DIR
environment variable. Intermediate products and outputs are written inside the
repository.
"""

import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Input data (not distributed with the code; see README.md for sources)
# ---------------------------------------------------------------------------
DATA_DIR = Path(os.environ.get("HORMUZ_DATA_DIR", REPO_DIR / "input_data"))

# TROPOMI L2 files, already spatially subset to the study box at download:
#   tropomi/NO2/<year>/S5P_*_L2__NO2____*.nc4
#   tropomi/SO2/<year>/S5P_*_L2__SO2____*.nc4
TROPOMI_DIR = DATA_DIR / "tropomi"
#   tropomi_malacca/NO2/<year>/S5P_*_L2__NO2____*.nc4
TROPOMI_MALACCA_DIR = DATA_DIR / "tropomi_malacca"

OMI_DIR = DATA_DIR / "omi_so2"              # so2_YYYYMM.csv (lat, lon, date, value [DU])
SHIP_DIR = DATA_DIR / "ship_activity"       # presence_daily_*.csv (lat, lon, date, vessel_count)
GEOSCHEM_DIR = DATA_DIR / "geoschem"        # GEOSChem.SpeciesConc.*_0000z.nc4
CEDS_NO_FILE = DATA_DIR / "ceds" / "NO-em-anthro_CMIP_CEDS_2023.nc"
CEDS_SO2_FILE = DATA_DIR / "ceds" / "SO2-em-anthro_CMIP_CEDS_2023.nc"
BORDERS_FILE = DATA_DIR / "natural_earth" / "ne_50m_admin_0_countries.shp"

# ---------------------------------------------------------------------------
# Intermediate products (written by preprocessing/ and cached by the plots)
# ---------------------------------------------------------------------------
WORK_DIR = REPO_DIR / "intermediate"
STACK_DIR = WORK_DIR / "gridded_stacks"     # daily 0.05 deg TROPOMI stacks
MASK_DIR = WORK_DIR / "ocean_masks"         # cached ocean masks
TIMESERIES_DIR = WORK_DIR / "timeseries"    # area-mean series written while gridding

# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
OUTPUT_DIR = REPO_DIR / "output"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

# ---------------------------------------------------------------------------
# Study regions: (lon_min, lon_max, lat_min, lat_max)
# ---------------------------------------------------------------------------
HORMUZ_BBOX = (46, 65, 22, 30)
MALACCA_BBOX = (94, 107, -2, 9)


def bbox_label(bbox):
    """Return the label used in file names, e.g. '46_65_22_30'."""
    return "_".join(str(value) for value in bbox)
