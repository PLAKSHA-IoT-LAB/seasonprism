"""MODULE 7 — CHANDIGARH URBAN POLLUTION FEATURE SPACES
Purpose: identify dominant pollutant feature spaces and dynamic cluster regimes across Chandigarh Sectors 22, 25 and 53.
Inputs: cleaned CPCB hourly sector CSVs; rebuildable 365-day climatology intermediates are regenerated from raw files when absent.
Outputs: dominant-space ranking, per-k diagnostics, LDA equations, static heatmaps, diurnal GIFs and sector-level summary tables.
Method: dCor-based pollutant association/feature screening; equal-weight normalized Silhouette, Calinski–Harabasz and inverse Davies–Bouldin composite to rank feature spaces; inertia/Kneedle selection with curve-shape detection; sector-specific clustering and visual diagnostics. This module's own minimum cluster size is >=4 observations.
Execution/dependency: independent urban-pollution branch; the three sectors run concurrently.

"""
# ==============================================================================
# CHANDIGARH URBAN POLLUTION SPACES, STATIC HEATMAPS & DIURNAL GIFS
# Complete Pipeline (Sections 1-25): dCor Composite Feature-Space Selection,
# Dynamic Inertia Elbow K Selection, Per-k Diagnostics, LDA Equations, Heatmaps & GIFs
# Stage 1: mean equal-weight composite of min-max Silhouette, CH and inverse DB
# selects the dominant feature space. Stage 2: K is selected by Kneedle after
# automatic inertia-curve shape/direction detection (find_shape). Every cluster
# must contain at least 4 observations. Three sectors run concurrently.
# ==============================================================================

import itertools
import math
import os
import time
import warnings
from pathlib import Path
from textwrap import fill
from concurrent.futures import ThreadPoolExecutor, as_completed

from threadpoolctl import threadpool_limits

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
import dcor
_dcor_package = dcor
from PIL import Image

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)

try:
    from kneed import KneeLocator, find_shape
except ImportError:
    try:
        from kneed import KneeLocator
        from kneed.shape_detector import find_shape
    except ImportError:
        KneeLocator = None
        find_shape = None

try:
    from IPython.display import display
except ImportError:
    display = print

warnings.filterwarnings("ignore", category=FutureWarning)

# ==============================================================================
# SECTIONS 1–5: CONFIGURATION, FILE PATH RESOLUTION & 365-DAY CLIMATOLOGY LOAD
# ==============================================================================
# The working directory may have been deleted.  Raw inputs are the primary
# source of truth; the 365-day wide climatology is an intermediate that this
# module now regenerates automatically when it is absent.
CHAND_DATA_DIR = Path(os.environ.get(
    "CHAND_DATA_DIR", "/home/administrator/pg_era5_workspace/chand_poll"
)).expanduser()
CHAND_FALLBACK_DIR = Path(os.environ.get("CHAND_FALLBACK_DIR", str(CHAND_DATA_DIR))).expanduser()
# Separate generated files from the read-only CPCB inputs.
CHAND_OUTPUT_DIR = Path(os.environ.get(
    "CHAND_OUTPUT_DIR", str(CHAND_DATA_DIR.parent / "new_run" / "module_7_chandigarh")
)).expanduser().resolve()
CHAND_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SECTORS = ["Sector 22", "Sector 25", "Sector 53"]
STUDY_START = pd.Timestamp("2022-01-01 00:00:00")
STUDY_END = pd.Timestamp("2024-10-20 23:00:00")
STUDY_YEARS = [2022, 2023, 2024]
ROUND_INPUT_TO_2DP = True

RAW_FILE_STEMS = {
    "Sector 22": "Sector_22_Chandigarh_pollution_2022_2024_cleaned",
    "Sector 25": "Sector_25_Chandigarh_pollution_2020_2024_cleaned",
    "Sector 53": "Sector_53_Chandigarh_pollution_2022_2024_cleaned",
}

# Same feature set used by the stored CPCB 365-day climatology.  O-Xylene is
# intentionally excluded, as in the original dCor feature-screening analysis.
CLIMATOLOGY_FEATURES = [
    "PM2.5 (µg/m³)", "PM10 (µg/m³)", "NO (µg/m³)", "NO2 (µg/m³)",
    "NOx (ppb)", "NH3 (µg/m³)", "SO2 (µg/m³)", "CO (mg/m³)",
    "Ozone (µg/m³)", "Benzene (µg/m³)", "Toluene (µg/m³)",
    "Xylene (µg/m³)", "Eth-Benzene (µg/m³)", "MP-Xylene (µg/m³)",
    "AT (°C)", "TOT-RF (mm)",
]
RAIN_FEATURE = "TOT-RF (mm)"
CLIMATOLOGY_BASENAME = "Chandigarh_3_sectors_365day_dcor_climatology_wide_2022-2024.csv"


def _resolve_raw_file(stem):
    search_folders = []
    for folder in (CHAND_DATA_DIR, Path.cwd(), CHAND_FALLBACK_DIR):
        if folder not in search_folders:
            search_folders.append(folder)
    for folder in search_folders:
        for suffix in ("", "(2)", "(1)"):
            candidate = folder / f"{stem}{suffix}.csv"
            if candidate.is_file():
                return candidate
    searched = ", ".join(str(x) for x in search_folders)
    raise FileNotFoundError(
        f"Missing raw sector input '{stem}.csv'. Searched: {searched}. "
        "Restore the three cleaned CPCB sector CSVs; the climatology can be "
        "rebuilt from them, but cannot be recreated without the raw inputs."
    )


RAW_SOURCE_FILES = {
    sector: _resolve_raw_file(stem) for sector, stem in RAW_FILE_STEMS.items()
}


def _build_365day_climatology_from_raw(raw_source_files, output_path):
    """Rebuild the exact 2022-01-01..2024-10-20 climatology used by dCor.

    Method verified against the previously saved wide climatology:
      * pollutant/temperature daily value = hourly mean, accepted only when
        that feature has >12 valid hourly records on the day;
      * TOT-RF daily value = hourly sum, accepted only with 24/24 records;
      * climatology = mean of accepted daily values for each literal DOY;
      * retain leap-day DOY 60, exclude only DOY 366; do not shift dates.
    """
    expected_doys = np.arange(1, 366, dtype=int)
    wide = pd.DataFrame({
        "DOY": expected_doys,
        "DOY_Label": [f"DOY {d:03d}" for d in expected_doys],
    })

    for sector in SECTORS:
        source = Path(raw_source_files[sector])
        raw = pd.read_csv(source, parse_dates=["Timestamp"])
        if "Timestamp" not in raw.columns:
            raise ValueError(f"{source} is missing required Timestamp column")
        missing_features = [f for f in CLIMATOLOGY_FEATURES if f not in raw.columns]
        if missing_features:
            raise ValueError(
                f"{sector} source {source} is missing climatology features: {missing_features}"
            )

        raw = raw.loc[raw["Timestamp"].between(STUDY_START, STUDY_END)].copy()
        if raw.empty:
            raise ValueError(f"No observations for {sector} inside {STUDY_START}..{STUDY_END}")
        raw[CLIMATOLOGY_FEATURES] = raw[CLIMATOLOGY_FEATURES].apply(
            pd.to_numeric, errors="coerce"
        )
        raw["Date"] = raw["Timestamp"].dt.normalize()
        raw["DOY"] = raw["Timestamp"].dt.dayofyear
        # The 365-slot calendar keeps Feb 29 (DOY 60) and removes leap-year
        # Dec 31 (DOY 366), matching the existing project convention.
        raw = raw.loc[raw["DOY"].between(1, 365)].copy()

        grouped = raw.groupby(["Date", "DOY"], sort=True)
        daily = grouped[CLIMATOLOGY_FEATURES].mean()
        daily_counts = grouped[CLIMATOLOGY_FEATURES].count()

        for feature in CLIMATOLOGY_FEATURES:
            if feature == RAIN_FEATURE:
                # TOT-RF is an hourly increment; form a daily total, but only
                # from complete 24-hour days, as in the original climatology.
                daily[feature] = grouped[feature].sum(min_count=1)
                daily.loc[daily_counts[feature] != 24, feature] = np.nan
            else:
                # Require >12 valid hourly observations for a daily state value.
                daily.loc[daily_counts[feature] <= 12, feature] = np.nan

        profile = daily.groupby(level="DOY")[CLIMATOLOGY_FEATURES].mean().reindex(expected_doys)
        if profile.isna().any().any() or not np.isfinite(profile.to_numpy(dtype=float)).all():
            bad = profile.columns[profile.isna().any()].tolist()
            raise ValueError(
                f"Cannot construct a complete 365-day profile for {sector}; "
                f"features with missing DOYs: {bad}. No interpolation/imputation was applied."
            )

        for feature in CLIMATOLOGY_FEATURES:
            values = profile[feature].to_numpy(dtype=float)
            if ROUND_INPUT_TO_2DP:
                # The original CSV retains full precision; rounding is applied
                # after load before dCor. Preserve that here as well.
                pass
            wide[f"{sector} | {feature}"] = values

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(output_path, index=False, float_format="%.12g")
    print(
        f"[Climatology] Generated 365-day three-sector climatology from raw CPCB inputs: "
        f"{output_path} ({len(wide)} DOYs, {len(CLIMATOLOGY_FEATURES)} features/sector)."
    )
    return output_path


def _resolve_or_build_climatology():
    names = [
        "Chandigarh_3_sectors_365day_dcor_climatology_wide_2022-2024(3).csv",
        "Chandigarh_3_sectors_365day_dcor_climatology_wide_2022-2024(2).csv",
        "Chandigarh_3_sectors_365day_dcor_climatology_wide_2022-2024(1).csv",
        CLIMATOLOGY_BASENAME,
    ]
    for folder in (CHAND_DATA_DIR, Path.cwd(), CHAND_FALLBACK_DIR):
        for name in names:
            candidate = folder / name
            if candidate.is_file():
                print(f"[Climatology] Using existing 365-day climatology: {candidate}")
                return candidate
    # Missing intermediate? Recreate it from the three retained raw source CSVs.
    return _build_365day_climatology_from_raw(
        RAW_SOURCE_FILES, CHAND_OUTPUT_DIR / CLIMATOLOGY_BASENAME
    )


CLIMATOLOGY_PATH = _resolve_or_build_climatology()

SAMPLE_HOURS = [0, 5, 10, 15, 20]
SAMPLE_TIME_LABELS = {hour: f"{hour:02d}:00 IST" for hour in SAMPLE_HOURS}
ALL_HOURS = list(range(24))
HOUR_TIME_LABELS = {hour: f"{hour:02d}:00 IST" for hour in ALL_HOURS}
K_VALUES = list(range(2, 9))
CANDIDATE_SPACE_SIZES = (2, 3)
RANDOM_STATE = 42

SEARCH_MAX_PER_YEAR_HOUR = 50
SILHOUETTE_SAMPLE_SIZE = 250
KMEANS_N_INIT_SEARCH = 3
KMEANS_N_INIT_FINAL = 20
KMEANS_MAX_ITER = 120
MIN_CLUSTER_SIZE = 4  # strict rule: every cluster must contain >3 observations
MIN_ELIGIBLE_K_PER_SPACE = 5
MAX_SECTOR_WORKERS = min(3, len(SECTORS))
KNEE_SENSITIVITY = 1.0
SOFT_POSTERIOR_THRESHOLD = 0.60
SOFT_MARGIN_THRESHOLD = 0.15

FEATURE_TERTILE_CUT = 1 / 3
EDGE_TERTILE_CUT = 1 / 3

REGIME_COLORS = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#B279A2",
    "#72B7B2",
    "#FF9DA6",
    "#9D755D",
]
MISSING_COLOR = "#D9D9D9"
SOFT_DOT_COLOR = "#111111"

DISPLAY_NAME_MAP = {
    "PM2.5 (µg/m³)": "PM2.5",
    "PM10 (µg/m³)": "PM10",
    "NO (µg/m³)": "NO",
    "NO2 (µg/m³)": "NO2",
    "NOx (ppb)": "NOx",
    "NH3 (µg/m³)": "NH3",
    "SO2 (µg/m³)": "SO2",
    "CO (mg/m³)": "CO",
    "Ozone (µg/m³)": "Ozone",
    "Benzene (µg/m³)": "Benzene",
    "Toluene (µg/m³)": "Toluene",
    "Xylene (µg/m³)": "Xylene",
    "Eth-Benzene (µg/m³)": "Eth-Benzene",
    "MP-Xylene (µg/m³)": "MP-Xylene",
    "AT (°C)": "Air temp.",
    "TOT-RF (mm)": "Rain",
}

OUT_DIR = CHAND_OUTPUT_DIR / "sectorwise_pollution_regime_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean up any stale prior outputs before regenerating
for _old_stem in [
    "pollution_regime_knee_selection",
    "pollution_regime_k_composite_selection",
    "pollution_regime_k_selection_diagnostics",
    "pollution_dominant_space_candidates",
    "pollution_regimes_3sectors_4times_2022-2024",
    "pollution_dominant_space_selection_table",
    "pollution_regime_lda_score_equations_table",
    "pollution_regime_inertia_elbow_diagnostics",
]:
    for _old_suffix in (".png", ".svg"):
        _old_path = OUT_DIR / f"{_old_stem}{_old_suffix}"
        if _old_path.exists():
            _old_path.unlink()


def short_name(feature: str) -> str:
    return DISPLAY_NAME_MAP.get(feature, feature)


def space_label(space) -> str:
    return " + ".join(short_name(f) for f in space)


def is_o_xylene(name: str) -> bool:
    normalized = name.lower().replace(" ", "").replace("-", "").replace("_", "")
    return normalized.startswith("oxylene")


clim_df = pd.read_csv(CLIMATOLOGY_PATH)
clim_df["DOY"] = pd.to_numeric(clim_df["DOY"], errors="raise")
clim_df = clim_df.sort_values("DOY").reset_index(drop=True)
if len(clim_df) != 365:
    raise ValueError(f"Expected 365 climatology rows; found {len(clim_df)}.")

columns_by_sector = {
    sector: {
        col.split(" | ", 1)[1]: col
        for col in clim_df.columns
        if col.startswith(f"{sector} | ")
    }
    for sector in SECTORS
}

features = [
    f
    for f in columns_by_sector["Sector 22"].keys()
    if all(f in columns_by_sector[s] for s in SECTORS) and not is_o_xylene(f)
]
n_features = len(features)

profiles = {}
for sector in SECTORS:
    sector_cols = [columns_by_sector[sector][f] for f in features]
    vals = clim_df[sector_cols].apply(pd.to_numeric, errors="coerce")
    if vals.isna().any().any() or not np.isfinite(vals.to_numpy(dtype=float)).all():
        raise ValueError(f"{sector} contains missing or non-finite climatology values.")
    vals.columns = features
    if ROUND_INPUT_TO_2DP:
        vals = vals.round(2)
    profiles[sector] = vals


# ==============================================================================
# SECTIONS 6–8: 365-DAY dCor MATRICES & SHARED TERTILE COLOR SCALE
# ==============================================================================
def distance_correlation_matrix(climatology, variable_names):
    X = climatology[variable_names].to_numpy(dtype=float)
    n_vars = len(variable_names)
    matrix = np.eye(n_vars, dtype=float)
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            val = float(dcor.distance_correlation(X[:, i], X[:, j]))
            matrix[i, j] = matrix[j, i] = val
    return pd.DataFrame(matrix, index=variable_names, columns=variable_names)


dcorr_matrices = {s: distance_correlation_matrix(profiles[s], features) for s in SECTORS}

upper_triangle = np.triu_indices(n_features, k=1)
pooled_dcor_values = np.concatenate(
    [dcorr_matrices[s].to_numpy()[upper_triangle] for s in SECTORS]
)
q33, q67 = np.quantile(pooled_dcor_values, [1 / 3, 2 / 3])

blue_colors = ["#DEEBF7", "#6BAED6", "#08519C"]
cmap_dcor = ListedColormap(blue_colors)
boundaries_dcor = [0.0, q33, q67, 1.0]
norm_dcor = BoundaryNorm(boundaries_dcor, ncolors=cmap_dcor.N, clip=True)
display_labels = [short_name(f) for f in features]


# ==============================================================================
# SECTIONS 9–12: RAW HOURLY COVERAGE AUDIT & 3-SECTOR dCor HEATMAP
# ==============================================================================
RAIN_FEATURE = "TOT-RF (mm)"
POLLUTANT_TEMP_FEATURES = [f for f in features if f != RAIN_FEATURE]
RAW_REQUIRED_FEATURES = POLLUTANT_TEMP_FEATURES + [RAIN_FEATURE]
STUDY_DATES = pd.date_range(start=STUDY_START.normalize(), end=STUDY_END.normalize(), freq="D")


def compress_date_ranges(dates):
    dates = pd.DatetimeIndex(dates).normalize().unique().sort_values()
    if len(dates) == 0:
        return "None"
    ranges = []
    start = previous = dates[0]
    for current in dates[1:]:
        if (current - previous).days > 1:
            ranges.append((start, previous))
            start = current
        previous = current
    ranges.append((start, previous))
    formatted = []
    for s, e in ranges:
        if s == e:
            formatted.append(s.strftime("%d %b"))
        elif s.month == e.month:
            formatted.append(f"{s.strftime('%d')}–{e.strftime('%d %b')}")
        else:
            formatted.append(f"{s.strftime('%d %b')}–{e.strftime('%d %b')}")
    return ", ".join(formatted)


def expected_dates_for_year(year):
    y_start = max(STUDY_START.normalize(), pd.Timestamp(year=year, month=1, day=1))
    y_end = min(STUDY_END.normalize(), pd.Timestamp(year=year, month=12, day=31))
    return pd.DatetimeIndex([]) if y_start > y_end else pd.date_range(start=y_start, end=y_end, freq="D")


coverage_text = {}
coverage_summary = []
variable_coverage_summary = []

for sector in SECTORS:
    raw = pd.read_csv(RAW_SOURCE_FILES[sector])
    raw["Timestamp"] = pd.to_datetime(raw["Timestamp"], errors="coerce")
    raw = raw.dropna(subset=["Timestamp"]).copy()
    raw = raw.loc[raw["Timestamp"].between(STUDY_START, STUDY_END)].copy()
    raw[RAW_REQUIRED_FEATURES] = raw[RAW_REQUIRED_FEATURES].apply(pd.to_numeric, errors="coerce")
    raw["Date"] = raw["Timestamp"].dt.normalize()

    daily_counts = (
        raw.groupby("Date")[RAW_REQUIRED_FEATURES]
        .count()
        .reindex(STUDY_DATES, fill_value=0)
        .astype(int)
    )

    variable_support = pd.DataFrame(index=STUDY_DATES, columns=POLLUTANT_TEMP_FEATURES, dtype=bool)
    for feat in POLLUTANT_TEMP_FEATURES:
        c = daily_counts[feat]
        fully_obs = c.eq(24)
        reconstructable = c.gt(12) & c.lt(24) & c.shift(1).gt(12) & c.shift(-1).gt(12)
        variable_support[feat] = fully_obs | reconstructable

    pt_joint_supported = variable_support.all(axis=1)
    pt_counts = daily_counts[POLLUTANT_TEMP_FEATURES]
    pt_fully_observed = pt_counts.eq(24).all(axis=1)
    pt_partial_candidates = pt_counts.gt(12).all(axis=1) & ~pt_fully_observed
    pt_reconstructed_days = pt_joint_supported & ~pt_fully_observed
    rain_complete = daily_counts[RAIN_FEATURE].eq(24)

    annual_lines = []
    for year in STUDY_YEARS:
        exp_dates = expected_dates_for_year(year)
        n_exp = len(exp_dates)
        pt_valid = pt_joint_supported.reindex(exp_dates, fill_value=False)
        rain_valid = rain_complete.reindex(exp_dates, fill_value=False)

        n_pt_sup = int(pt_valid.sum())
        n_pt_full = int(pt_fully_observed.reindex(exp_dates, fill_value=False).sum())
        n_pt_cand = int(pt_partial_candidates.reindex(exp_dates, fill_value=False).sum())
        n_pt_rec = int(pt_reconstructed_days.reindex(exp_dates, fill_value=False).sum())
        n_rain_comp = int(rain_valid.sum())

        pt_gap_dates = exp_dates[~pt_valid.to_numpy()]
        rain_gap_dates = exp_dates[~rain_valid.to_numpy()]
        pt_gaps = compress_date_ranges(pt_gap_dates)
        rain_gaps = compress_date_ranges(rain_gap_dates)

        line = f"{year}: P/T {n_pt_sup}/{n_exp}; Rain {n_rain_comp}/{n_exp}"
        if n_pt_cand:
            line += f"\n  P/T partial candidates: {n_pt_cand}; reconstructed-support days: {n_pt_rec}"
        if len(pt_gap_dates):
            line += f"\n  P/T unsupported: {pt_gaps}"
        if len(rain_gap_dates):
            line += f"\n  Rain incomplete: {rain_gaps}"
        if year == 2024:
            line += " (through 20 Oct)"
        annual_lines.append(line)

        coverage_summary.append({
            "Sector": sector,
            "Year": year,
            "Expected_calendar_days": n_exp,
            "PT_joint_supported_days": n_pt_sup,
            "PT_fully_observed_days": n_pt_full,
            "PT_partial_candidate_days": n_pt_cand,
            "PT_reconstructed_support_days": n_pt_rec,
            "PT_unsupported_days": n_exp - n_pt_sup,
            "Rain_complete_24h_days": n_rain_comp,
            "Rain_incomplete_days": n_exp - n_rain_comp,
            "PT_unsupported_date_ranges": pt_gaps,
            "Rain_incomplete_date_ranges": rain_gaps,
        })

        year_counts = daily_counts.reindex(exp_dates)
        for feat in RAW_REQUIRED_FEATURES:
            cnts = year_counts[feat]
            n_f = int(cnts.eq(24).sum())
            n_g12 = int(cnts.gt(12).sum())
            n_p = int((cnts.gt(12) & cnts.lt(24)).sum())
            if feat == RAIN_FEATURE:
                n_rec_v = 0
                n_sup_v = n_f
            else:
                part_rec = (
                    cnts.gt(12)
                    & cnts.lt(24)
                    & daily_counts[feat].shift(1).reindex(exp_dates).gt(12)
                    & daily_counts[feat].shift(-1).reindex(exp_dates).gt(12)
                )
                n_rec_v = int(part_rec.sum())
                n_sup_v = n_f + n_rec_v
            variable_coverage_summary.append({
                "Sector": sector,
                "Year": year,
                "Variable": feat,
                "Expected_days": n_exp,
                "Days_with_24_valid_hours": n_f,
                "Days_with_more_than_12_valid_hours": n_g12,
                "Partial_days_13_to_23_hours": n_p,
                "Partial_days_with_adjacent_day_support": n_rec_v,
                "Supported_daily_values": n_sup_v,
            })

    coverage_text[sector] = "\n".join(annual_lines)

coverage_summary_df = pd.DataFrame(coverage_summary)
variable_coverage_df = pd.DataFrame(variable_coverage_summary)
coverage_summary_df.to_csv(CHAND_OUTPUT_DIR / "Chandigarh_3_sectors_raw_hourly_coverage_summary_2022-2024.csv", index=False)
variable_coverage_df.to_csv(CHAND_OUTPUT_DIR / "Chandigarh_3_sectors_raw_hourly_variable_coverage_2022-2024.csv", index=False)

fig = plt.figure(figsize=(23, 10.5))
gs = fig.add_gridspec(
    nrows=2, ncols=4, height_ratios=[1.65, 8.35], width_ratios=[1, 1, 1, 0.065], hspace=0.025, wspace=0.38
)
header_axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
fig.add_subplot(gs[0, 3]).axis("off")
axes = [fig.add_subplot(gs[1, i]) for i in range(3)]
cbar_ax = fig.add_subplot(gs[1, 3])
positions = np.arange(n_features)

for header_ax, ax, sector in zip(header_axes, axes, SECTORS):
    matrix = dcorr_matrices[sector].to_numpy()
    header_ax.set_axis_off()
    header_ax.text(0.5, 0.88, sector, transform=header_ax.transAxes, ha="center", va="center", fontsize=16, fontweight="bold")
    header_ax.text(0.5, 0.70, coverage_text[sector], transform=header_ax.transAxes, ha="center", va="top", fontsize=10.5, linespacing=1.25)

    ax.imshow(matrix, cmap=cmap_dcor, norm=norm_dcor, aspect="equal", interpolation="nearest")
    ax.set_xticks(positions)
    ax.set_yticks(positions)
    ax.set_xticklabels(display_labels, rotation=55, ha="right", rotation_mode="anchor", fontsize=16)
    ax.set_yticklabels(display_labels, fontsize=16)
    ax.set_xticks(positions - 0.5, minor=True)
    ax.set_yticks(positions - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.55)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(which="major", length=0, pad=4)

    for i in range(n_features):
        for j in range(n_features):
            val = matrix[i, j]
            ax.text(
                j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.8,
                fontweight="medium", color="white" if val >= q67 else "black"
            )
    ax.set_xlim(-0.5, n_features - 0.5)
    ax.set_ylim(n_features - 0.5, -0.5)
    ax.set_anchor("C")
    ax.margins(0)

sm_dcor = ScalarMappable(norm=norm_dcor, cmap=cmap_dcor)
sm_dcor.set_array([])
cb = fig.colorbar(
    sm_dcor, cax=cbar_ax, boundaries=boundaries_dcor, spacing="proportional",
    ticks=[q33 / 2, (q33 + q67) / 2, (q67 + 1.0) / 2]
)
cb.ax.set_yticklabels([f"Low\n0.00–{q33:.2f}", f"Mid\n{q33:.2f}–{q67:.2f}", f"High\n{q67:.2f}–1.00"])
cb.ax.tick_params(labelsize=9, length=0, pad=5)
cb.set_label("Distance correlation\n(pooled tertile ranges)", fontsize=16, labelpad=12)

fig.suptitle(
    "Distance correlation of 365-day pollution and weather climatologies (2022–2024; 2024 through 20 October)",
    fontsize=16, fontweight="medium", y=0.975
)
fig.subplots_adjust(left=0.055, right=0.965, top=0.89, bottom=0.13)
fig.savefig(CHAND_OUTPUT_DIR / "dcor_heatmap_sec22_sec25_sec53_2022-2024.png", dpi=300, bbox_inches="tight", pad_inches=0.12, facecolor="white")
fig.savefig(OUT_DIR / "dcor_heatmap_sec22_sec25_sec53_2022-2024.png", dpi=300, bbox_inches="tight", pad_inches=0.12, facecolor="white")
plt.show()


# ==============================================================================
# SECTIONS 13–16: dCor SCREENING, ALL-HOUR LOAD & DOMINANT SPACE SEARCH
# ==============================================================================
def minmax_goodness(values: pd.Series, *, higher_is_better: bool) -> pd.Series:
    x = pd.to_numeric(values, errors="coerce").astype(float)
    out = pd.Series(np.nan, index=x.index, dtype=float)
    finite = x.notna() & np.isfinite(x)
    if not finite.any():
        return out
    lo, hi = float(x.loc[finite].min()), float(x.loc[finite].max())
    if np.isclose(hi, lo):
        out.loc[finite] = 0.0
        return out
    scaled = (x.loc[finite] - lo) / (hi - lo)
    out.loc[finite] = scaled if higher_is_better else (1.0 - scaled)
    return out


def select_optimal_k_by_inertia(k_metrics: pd.DataFrame, *, min_cluster_size: int = MIN_CLUSTER_SIZE):
    """Select K from inertia using automatically detected curve shape and direction.

    Silhouette, CH and inverse-normalised DB are retained as diagnostics only.
    Kneedle is applied only to candidate K values whose smallest cluster has at
    least ``min_cluster_size`` observations. No ineligible-k or composite-score
    fallback is permitted.
    """
    if KneeLocator is None or find_shape is None:
        raise ImportError(
            "Dynamic inertia-elbow selection requires kneed. Install it with: pip install kneed"
        )
    required = {"k", "inertia", "smallest_cluster_n", "n_samples"}
    missing = required.difference(k_metrics.columns)
    if missing:
        raise ValueError(f"K diagnostics are missing required columns: {sorted(missing)}")

    d = k_metrics.copy().sort_values("k").reset_index(drop=True)
    d["min_cluster_size_required"] = int(min_cluster_size)
    d["eligible_cluster_size"] = (
        pd.to_numeric(d["smallest_cluster_n"], errors="coerce") >= int(min_cluster_size)
    )
    d["eligible_for_knee"] = (
        d["eligible_cluster_size"]
        & np.isfinite(pd.to_numeric(d["inertia"], errors="coerce"))
    )
    d["selected_by_knee"] = False
    d["knee_status"] = np.where(d["eligible_for_knee"], "eligible_not_selected", "ineligible")
    d["knee_curve_type"] = ""
    d["knee_curve_direction"] = ""
    d["silhouette_minmax_score"] = np.nan
    d["ch_minmax_score"] = np.nan
    d["db_inverse_minmax_score"] = np.nan
    d["composite_k_score"] = np.nan  # diagnostics only; never selects K

    metric_cols = ["silhouette", "calinski_harabasz", "davies_bouldin"]
    metric_ok = d["eligible_for_knee"] & np.isfinite(
        d[metric_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    ).all(axis=1)
    metric_pool = d.loc[metric_ok]
    if not metric_pool.empty:
        d.loc[metric_pool.index, "silhouette_minmax_score"] = minmax_goodness(
            metric_pool["silhouette"], higher_is_better=True
        )
        d.loc[metric_pool.index, "ch_minmax_score"] = minmax_goodness(
            metric_pool["calinski_harabasz"], higher_is_better=True
        )
        d.loc[metric_pool.index, "db_inverse_minmax_score"] = minmax_goodness(
            metric_pool["davies_bouldin"], higher_is_better=False
        )
        d.loc[metric_pool.index, "composite_k_score"] = d.loc[
            metric_pool.index,
            ["silhouette_minmax_score", "ch_minmax_score", "db_inverse_minmax_score"],
        ].mean(axis=1)

    candidates = d.loc[d["eligible_for_knee"]].sort_values("k")
    if len(candidates) < 3:
        raise RuntimeError(
            f"Dynamic elbow selection requires at least 3 eligible K values; "
            f"only {len(candidates)} satisfy the >= {min_cluster_size} cluster-size guard."
        )

    x = candidates["k"].to_numpy(dtype=int)
    y = candidates["inertia"].to_numpy(dtype=float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Eligible K/inertia values contain non-finite values.")
    if len(np.unique(x)) != len(x):
        raise ValueError("Eligible K values must be unique for KneeLocator.")

    direction, curve = find_shape(x, y)  # auto-detect BOTH curve shape and direction
    if direction not in {"increasing", "decreasing"} or curve not in {"concave", "convex"}:
        raise RuntimeError(
            f"find_shape returned unsupported values: direction={direction!r}, curve={curve!r}"
        )

    knee_locator = KneeLocator(
        x,
        y,
        curve=curve,
        direction=direction,
        S=KNEE_SENSITIVITY,
        interp_method="interp1d",
        online=False,
    )
    knee_value = knee_locator.knee
    if knee_value is None:
        raise RuntimeError(
            "KneeLocator did not identify a knee/elbow among eligible K values. "
            "No composite-score or fixed-K fallback was used. Inspect the exported inertia curve."
        )

    nearest_idx = int(np.argmin(np.abs(x.astype(float) - float(knee_value))))
    selected_k = int(x[nearest_idx])
    if not np.isclose(float(knee_value), float(selected_k), rtol=0.0, atol=1e-8):
        raise RuntimeError(
            f"KneeLocator returned K={knee_value}, which does not match an evaluated integer K."
        )

    selected_rows = d.index[d["k"].astype(int).eq(selected_k)]
    if len(selected_rows) != 1:
        raise RuntimeError(f"Selected K={selected_k} is not uniquely represented in the K diagnostics.")
    selected_idx = int(selected_rows[0])
    d.loc[:, "knee_curve_type"] = curve
    d.loc[:, "knee_curve_direction"] = direction
    d.loc[selected_idx, "selected_by_knee"] = True
    d.loc[selected_idx, "knee_status"] = "selected_elbow"

    return d, selected_k, curve, direction, knee_locator


dcor_matrices = dcorr_matrices
feature_scores = []
selected_features_by_sector = {}
feature_thresholds = {}
edge_thresholds = {}
candidate_spaces_by_sector = {}

for sector in SECTORS:
    C_df = dcor_matrices[sector]
    C = C_df.to_numpy()
    mean_strength = (C.sum(axis=1) - 1.0) / (len(features) - 1)
    threshold_feature = float(np.nanquantile(mean_strength, FEATURE_TERTILE_CUT))
    feature_thresholds[sector] = threshold_feature
    kept = [f for f, s in zip(features, mean_strength) if s >= threshold_feature]
    selected_features_by_sector[sector] = kept

    upper = C[np.triu_indices(len(features), k=1)]
    threshold_edge = float(np.nanquantile(upper, EDGE_TERTILE_CUT))
    edge_thresholds[sector] = threshold_edge

    for f, score in zip(features, mean_strength):
        feature_scores.append({
            "Sector": sector,
            "Feature": f,
            "Mean_dCor_with_other_features": score,
            "Feature_q33_cutoff": threshold_feature,
            "Retained_upper_two_tertiles": bool(score >= threshold_feature),
        })

    candidates = []
    for size in CANDIDATE_SPACE_SIZES:
        for combo in itertools.combinations(kept, size):
            pair_vals = [C_df.loc[a, b] for a, b in itertools.combinations(combo, 2)]
            if pair_vals and all(v >= threshold_edge for v in pair_vals):
                candidates.append(tuple(combo))
    candidate_spaces_by_sector[sector] = candidates

pd.DataFrame(feature_scores).to_csv(OUT_DIR / "sector_feature_selection_by_dcor.csv", index=False)

print("FEATURE SCREENING FROM 365-DAY dCor CLIMATOLOGIES")
for sector in SECTORS:
    print(
        f"{sector}: retained {len(selected_features_by_sector[sector])}/{len(features)} features; "
        f"feature mean-dCor q33={feature_thresholds[sector]:.3f}; edge-dCor q33={edge_thresholds[sector]:.3f}; "
        f"eligible pair/triple spaces={len(candidate_spaces_by_sector[sector])}"
    )

hourly_data_by_sector = {}
raw_coverage_rows = []

for sector in SECTORS:
    raw = pd.read_csv(RAW_SOURCE_FILES[sector], parse_dates=["Timestamp"]).dropna(subset=["Timestamp"]).copy()
    raw = raw.loc[raw["Timestamp"].between(STUDY_START, STUDY_END)].sort_values("Timestamp").copy()
    raw["Year"] = raw["Timestamp"].dt.year
    raw["DOY"] = raw["Timestamp"].dt.dayofyear
    raw["Hour"] = raw["Timestamp"].dt.hour
    raw["SampleTimestamp_IST"] = raw["Timestamp"]
    raw["Sample_Time_IST"] = raw["Hour"].map(HOUR_TIME_LABELS)
    raw = raw.loc[raw["DOY"].between(1, 365)].copy()
    num_feats = selected_features_by_sector[sector]
    raw[num_feats] = raw[num_feats].apply(pd.to_numeric, errors="coerce")
    hourly_data_by_sector[sector] = raw.reset_index(drop=True)

    sampled = raw.loc[raw["Hour"].isin(SAMPLE_HOURS)].copy()
    for year in STUDY_YEARS:
        expected = 365 if year in (2022, 2023) else 294
        syear = sampled[sampled["Year"] == year]
        for hour in SAMPLE_HOURS:
            block = syear[syear["Hour"] == hour]
            raw_coverage_rows.append({
                "Sector": sector,
                "Year": year,
                "Interval_start_hour": hour,
                "Sample_Time_IST": SAMPLE_TIME_LABELS[hour],
                "Expected_DOY_cells": expected,
                "Rows_in_raw_sample": len(block),
                "Rows_complete_for_all_retained_features": int(block[num_feats].notna().all(axis=1).sum()),
            })

pd.DataFrame(raw_coverage_rows).to_csv(OUT_DIR / "sampled_interval_raw_coverage.csv", index=False)


def stratified_search_sample(core: pd.DataFrame) -> pd.DataFrame:
    if len(core) <= SEARCH_MAX_PER_YEAR_HOUR * len(STUDY_YEARS) * len(ALL_HOURS):
        return core.copy()
    pieces = []
    for (_, _), group in core.groupby(["Year", "Hour"], sort=True):
        pieces.append(group.sample(n=min(SEARCH_MAX_PER_YEAR_HOUR, len(group)), random_state=RANDOM_STATE))
    return pd.concat(pieces, axis=0).sort_values(["Year", "DOY", "Hour"]).reset_index(drop=True)


def evaluate_cluster_solution(X: np.ndarray, k: int, n_init: int, max_iter: int, sample_size: int):
    """Fit one KMeans trial and retain raw metrics plus an absolute-size audit."""
    if X.ndim != 2 or len(X) < 2 or k < 2 or k >= len(X):
        return None, None
    if np.unique(X, axis=0).shape[0] < k:
        return None, None
    km = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=n_init,
        max_iter=max_iter,
        algorithm="lloyd",
    )
    labels = km.fit_predict(X)
    counts = np.bincount(labels, minlength=k)
    if len(counts) != k or np.any(counts == 0):
        return None, None

    row = {
        "k": int(k),
        "n_samples": int(len(labels)),
        "inertia": float(km.inertia_),
        "smallest_cluster_n": int(counts.min()),
        "largest_cluster_n": int(counts.max()),
        "smallest_cluster_pct": float(100.0 * counts.min() / len(labels)),
        "min_cluster_size_required": int(MIN_CLUSTER_SIZE),
        "eligible_cluster_size": bool(counts.min() >= MIN_CLUSTER_SIZE),
        "silhouette": np.nan,
        "calinski_harabasz": np.nan,
        "davies_bouldin": np.nan,
        "metric_error": "",
    }
    try:
        sil_n = min(int(sample_size), len(labels))
        sil = silhouette_score(
            X,
            labels,
            sample_size=sil_n if sil_n < len(labels) else None,
            random_state=RANDOM_STATE,
        )
        row["silhouette"] = float(sil)
        row["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
        row["davies_bouldin"] = float(davies_bouldin_score(X, labels))
    except Exception as exc:
        row["metric_error"] = f"{type(exc).__name__}: {exc}"
    return row, (km, labels)


def _search_candidate_spaces_for_sector(sector: str):
    """Independent feature-space search worker; reads shared sector inputs only."""
    kept = selected_features_by_sector[sector]
    core = hourly_data_by_sector[sector].dropna(subset=kept).copy()
    if core.empty:
        raise RuntimeError(f"{sector}: no complete hourly rows remain for retained screening features.")
    search_core = stratified_search_sample(core)
    trial_rows = []
    id_rows = []
    for space_idx, space in enumerate(candidate_spaces_by_sector[sector], start=1):
        space_id = f"S{SECTORS.index(sector)+1:02d}_{space_idx:04d}"
        id_rows.append({
            "Sector": sector,
            "space_id": space_id,
            "features": " || ".join(space),
            "feature_space": space_label(space),
        })
        X = StandardScaler().fit_transform(search_core[list(space)].to_numpy(dtype=float))
        pair_values = [
            float(dcor_matrices[sector].loc[a, b])
            for a, b in itertools.combinations(space, 2)
        ]
        for k in K_VALUES:
            res, _ = evaluate_cluster_solution(
                X, k, KMEANS_N_INIT_SEARCH, KMEANS_MAX_ITER, SILHOUETTE_SAMPLE_SIZE
            )
            if res is None:
                continue
            trial_rows.append({
                "Sector": sector,
                "space_id": space_id,
                "feature_space": space_label(space),
                "features": " || ".join(space),
                "n_features": len(space),
                "n_search_rows": len(search_core),
                "edge_dcor_min": float(min(pair_values)) if pair_values else np.nan,
                "edge_dcor_mean": float(np.mean(pair_values)) if pair_values else np.nan,
                **res,
            })
    if not id_rows:
        raise RuntimeError(f"{sector}: dCor screening produced no candidate feature spaces.")
    return sector, trial_rows, id_rows


print(f"\n[Parallel] Searching candidate feature spaces across {len(SECTORS)} sectors...")
search_results_by_sector = {}
with threadpool_limits(limits=1):
    with ThreadPoolExecutor(max_workers=MAX_SECTOR_WORKERS) as executor:
        futures = {executor.submit(_search_candidate_spaces_for_sector, sector): sector for sector in SECTORS}
        for future in as_completed(futures):
            sector = futures[future]
            search_results_by_sector[sector] = future.result()
            print(f"  Completed candidate search: {sector}")

all_trial_rows = []
for sector in SECTORS:
    _, sector_rows, id_rows = search_results_by_sector[sector]
    all_trial_rows.extend(sector_rows)
    pd.DataFrame(id_rows).to_csv(
        OUT_DIR / f"{sector.lower().replace(' ', '_')}_candidate_space_ids.csv", index=False
    )

trials_df = pd.DataFrame(all_trial_rows)
if trials_df.empty:
    raise RuntimeError("No valid KMeans trials were produced for any Chandigarh candidate feature space.")

trials_df["eligible_cluster_size"] = (
    pd.to_numeric(trials_df["smallest_cluster_n"], errors="coerce") >= MIN_CLUSTER_SIZE
)
trials_df["silhouette_minmax_score"] = np.nan
trials_df["ch_minmax_score"] = np.nan
trials_df["db_inverse_minmax_score"] = np.nan
trials_df["trial_composite_score"] = np.nan

# Normalise each index within sector across ALL eligible feature-space × K trials.
# This is Stage 1 only: the resulting mean composite ranks feature spaces, not final K.
for sector in SECTORS:
    sector_mask = trials_df["Sector"].eq(sector)
    finite_metrics = np.isfinite(
        trials_df.loc[sector_mask, ["silhouette", "calinski_harabasz", "davies_bouldin"]]
        .apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    ).all(axis=1)
    eligible_mask = sector_mask & trials_df["eligible_cluster_size"] & pd.Series(
        finite_metrics, index=trials_df.index[sector_mask]
    ).reindex(trials_df.index, fill_value=False)
    pool = trials_df.loc[eligible_mask]
    if pool.empty:
        raise RuntimeError(
            f"{sector}: no candidate feature-space/K trials satisfy cluster_size >= {MIN_CLUSTER_SIZE} "
            "and have all three validation metrics. Cannot select a dominant feature space."
        )
    idx = pool.index
    trials_df.loc[idx, "silhouette_minmax_score"] = minmax_goodness(
        pool["silhouette"], higher_is_better=True
    )
    trials_df.loc[idx, "ch_minmax_score"] = minmax_goodness(
        pool["calinski_harabasz"], higher_is_better=True
    )
    trials_df.loc[idx, "db_inverse_minmax_score"] = minmax_goodness(
        pool["davies_bouldin"], higher_is_better=False
    )
    trials_df.loc[idx, "trial_composite_score"] = trials_df.loc[
        idx,
        ["silhouette_minmax_score", "ch_minmax_score", "db_inverse_minmax_score"],
    ].mean(axis=1)

space_summary_rows = []
for (sector, space_id), group in trials_df.groupby(["Sector", "space_id"], sort=False):
    elig = group[
        group["eligible_cluster_size"] & group["trial_composite_score"].notna()
    ]
    n_eligible_k = int(elig["k"].nunique())
    has_enough = n_eligible_k >= MIN_ELIGIBLE_K_PER_SPACE
    space_summary_rows.append({
        "Sector": sector,
        "space_id": space_id,
        "feature_space": group["feature_space"].iloc[0],
        "features": group["features"].iloc[0],
        "n_features": int(group["n_features"].iloc[0]),
        "n_k_values_evaluated": int(group["k"].nunique()),
        "n_eligible_k_values": n_eligible_k,
        "n_k_values_with_cluster_size_ge_4": int(group["eligible_cluster_size"].sum()),
        "mean_silhouette_eligible_k": float(elig["silhouette"].mean()) if not elig.empty else np.nan,
        "best_silhouette_eligible_k": float(elig["silhouette"].max()) if not elig.empty else np.nan,
        "best_silhouette_k": int(elig.loc[elig["silhouette"].idxmax(), "k"]) if not elig.empty else np.nan,
        "mean_CH_eligible_k": float(elig["calinski_harabasz"].mean()) if not elig.empty else np.nan,
        "mean_DB_eligible_k": float(elig["davies_bouldin"].mean()) if not elig.empty else np.nan,
        "mean_smallest_cluster_n_eligible_k": float(elig["smallest_cluster_n"].mean()) if not elig.empty else np.nan,
        "mean_smallest_cluster_pct_eligible_k": float(elig["smallest_cluster_pct"].mean()) if not elig.empty else np.nan,
        "composite_space_score": float(elig["trial_composite_score"].mean()) if has_enough else np.nan,
        "space_used_eligible_sweeps": bool(has_enough),
    })

space_summary_df = pd.DataFrame(space_summary_rows)
selected_spaces = {}
ranked_spaces_by_sector = {}
selected_space_rows = []

for sector in SECTORS:
    summary = space_summary_df[space_summary_df["Sector"] == sector].copy()
    eligible_spaces = summary[summary["space_used_eligible_sweeps"]].copy()
    if eligible_spaces.empty:
        eligible_counts = summary[["feature_space", "n_eligible_k_values"]].to_dict("records")
        raise RuntimeError(
            f"{sector}: no candidate feature space has at least {MIN_ELIGIBLE_K_PER_SPACE} eligible K values "
            f"(each cluster >= {MIN_CLUSTER_SIZE}). Counts: {eligible_counts}"
        )
    pool = eligible_spaces.sort_values(
        ["composite_space_score", "mean_silhouette_eligible_k", "mean_DB_eligible_k"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    winner = pool.iloc[0]
    selected_spaces[sector] = tuple(winner["features"].split(" || "))
    winner_dict = winner.to_dict()
    winner_dict["selection_fallback_used"] = False
    selected_space_rows.append(winner_dict)
    ranked_spaces_by_sector[sector] = pool

trials_df.to_csv(OUT_DIR / "candidate_space_k_sweep_metrics.csv", index=False)
space_summary_df.sort_values(["Sector", "composite_space_score"], ascending=[True, False]).to_csv(
    OUT_DIR / "dominant_clustering_spaces_ranked.csv", index=False
)
selected_spaces_df = pd.DataFrame(selected_space_rows)
selected_spaces_df.to_csv(OUT_DIR / "selected_dominant_spaces.csv", index=False)

print("\nDOMINANT CLUSTERING SPACES — TOP CANDIDATES PER SECTOR (DECREASING COMPOSITE SCORE)")
for sector in SECTORS:
    print(f"\n{sector}")
    display_cols = [
        "feature_space", "n_features", "composite_space_score",
        "mean_silhouette_eligible_k", "mean_CH_eligible_k",
        "mean_DB_eligible_k", "mean_smallest_cluster_pct_eligible_k",
        # Both counts are intentional: eligible K values also require finite
        # Silhouette/CH/DB metrics; size-pass counts report the size guard alone.
        "n_eligible_k_values", "n_k_values_with_cluster_size_ge_4",
    ]
    display(ranked_spaces_by_sector[sector][display_cols].head(10).round(4))


# ==============================================================================
# SECTIONS 17–18: FINAL POOLED KMEANS, LDA EQUATIONS & SOFT BOUNDARIES
# ==============================================================================
def _linear_equation_lhs(coefs, feature_names, intercept, lhs="score"):
    pieces = []
    for coef, feat in zip(coefs, feature_names):
        term = f"{abs(float(coef)):.6g}·x[{short_name(feat)}]"
        pieces.append(
            (("-" if coef < 0 else "") if not pieces else (" - " if coef < 0 else " + ")) + term
        )
    intercept_value = float(intercept)
    pieces.append((" - " if intercept_value < 0 else " + ") + f"{abs(intercept_value):.6g}")
    return f"{lhs} = " + "".join(pieces)


def _fit_final_sector_model(sector: str):
    """Fit selected-space K sweep, dynamic elbow, final KMeans and LDA for one sector."""
    print(f"[Parallel] Final K sweep/model fitting started: {sector}")
    selected_space = selected_spaces[sector]
    sampled = hourly_data_by_sector[sector].copy()
    train = (
        sampled.loc[sampled[list(selected_space)].notna().all(axis=1)]
        .copy()
        .sort_values("Timestamp")
        .reset_index(drop=True)
    )
    if train.empty:
        raise RuntimeError(f"{sector}: no complete hourly training rows for selected space {selected_space}.")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[list(selected_space)].to_numpy(dtype=float))
    sector_k_rows = []
    for k in K_VALUES:
        row, _ = evaluate_cluster_solution(
            X_train, k, KMEANS_N_INIT_FINAL, KMEANS_MAX_ITER, 1000
        )
        if row is not None:
            row.update({
                "Sector": sector,
                "feature_space": space_label(selected_space),
                "features": " || ".join(selected_space),
                "n_rows": len(train),
            })
            sector_k_rows.append(row)
    if not sector_k_rows:
        raise RuntimeError(f"{sector}: no valid KMeans solutions for the selected feature space.")

    sweep_df, selected_k, curve_type, curve_direction, knee_locator = select_optimal_k_by_inertia(
        pd.DataFrame(sector_k_rows), min_cluster_size=MIN_CLUSTER_SIZE
    )

    # Refit the definitive model at the detected elbow and independently re-check the size guard.
    kmeans = KMeans(
        n_clusters=selected_k,
        random_state=RANDOM_STATE,
        n_init=KMEANS_N_INIT_FINAL,
        max_iter=KMEANS_MAX_ITER,
        algorithm="lloyd",
    )
    raw_labels = kmeans.fit_predict(X_train)
    final_counts = np.bincount(raw_labels, minlength=selected_k)
    if len(final_counts) != selected_k or int(final_counts.min()) < MIN_CLUSTER_SIZE:
        raise RuntimeError(
            f"{sector}: refitted elbow K={selected_k} violates the strict minimum cluster size; "
            f"observed minimum={int(final_counts.min())}, required={MIN_CLUSTER_SIZE}."
        )

    pollutant_features = [
        f for f in selected_space if f not in ("AT (°C)", "TOT-RF (mm)")
    ] or list(selected_space)
    pollutant_indices = [selected_space.index(f) for f in pollutant_features]
    severity = {
        int(old_label): float(X_train[raw_labels == old_label][:, pollutant_indices].mean())
        for old_label in np.unique(raw_labels)
    }
    ordered_old_labels = sorted(severity, key=lambda label: severity[label])
    label_map = {old_label: new_label for new_label, old_label in enumerate(ordered_old_labels)}
    ordered_train_labels = np.array([label_map[int(label)] for label in raw_labels], dtype=int)

    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    lda.fit(X_train, ordered_train_labels)

    assignable = train.copy()
    X_assign = scaler.transform(assignable[list(selected_space)].to_numpy(dtype=float))
    ordered_assign_labels = np.array(
        [label_map[int(label)] for label in kmeans.predict(X_assign)], dtype=int
    )
    lda_probs = lda.predict_proba(X_assign)
    top1 = lda_probs.max(axis=1)
    sorted_probs = np.sort(lda_probs, axis=1)
    top2 = sorted_probs[:, -2] if lda_probs.shape[1] >= 2 else np.zeros(len(lda_probs))
    margin = top1 - top2
    soft_flag = (top1 < SOFT_POSTERIOR_THRESHOLD) | (margin < SOFT_MARGIN_THRESHOLD)

    assignable["SampleTimestamp_IST"] = assignable["Timestamp"]
    assignable["Sample_Time_IST"] = assignable["Hour"].map(HOUR_TIME_LABELS)
    assignable["Regime"] = ordered_assign_labels
    assignable["Regime_Label"] = [f"Regime {int(value)+1}" for value in ordered_assign_labels]
    assignable["LDA_Max_Probability"] = top1
    assignable["LDA_Top2_Margin"] = margin
    assignable["Soft_Boundary_Ambiguous"] = soft_flag
    assignable["Sector"] = sector
    assignable["Selected_Feature_Space"] = space_label(selected_space)
    assignable["Selected_k"] = selected_k

    label_frame = assignable[[
        "Sector", "Timestamp", "SampleTimestamp_IST", "Sample_Time_IST",
        "Year", "DOY", "Hour", "Regime", "Regime_Label",
        "LDA_Max_Probability", "LDA_Top2_Margin", "Soft_Boundary_Ambiguous",
        "Selected_Feature_Space", "Selected_k",
    ]].copy()

    lda_feature_names = list(selected_space)
    if len(lda.classes_) == 2 and lda.coef_.shape[0] == 1:
        score_coefs_z = np.vstack([-0.5 * lda.coef_[0], 0.5 * lda.coef_[0]])
        score_intercepts_z = np.array([
            -0.5 * float(lda.intercept_[0]),
            0.5 * float(lda.intercept_[0]),
        ])
    else:
        score_coefs_z = np.asarray(lda.coef_, dtype=float)
        score_intercepts_z = np.asarray(lda.intercept_, dtype=float)
    score_coefs = score_coefs_z / scaler.scale_[None, :]
    score_intercepts = score_intercepts_z - score_coefs @ scaler.mean_

    lda_equation_rows = []
    for class_row, class_label in enumerate(lda.classes_):
        equation = _linear_equation_lhs(
            score_coefs[class_row], lda_feature_names, score_intercepts[class_row], lhs="score"
        )
        lda_equation_rows.append({
            "Sector": sector,
            "Regime": f"Regime {int(class_label)+1}",
            "k": selected_k,
            "Feature_space": space_label(selected_space),
            "Equation_coordinates": "original selected-feature units (unstandardized)",
            "LDA_score_equation": equation,
            "Mean_standardized_pollutant_burden": severity[ordered_old_labels[int(class_label)]],
            "Training_rows": len(train),
        })

    lda_boundary_rows = []
    class_values = list(lda.classes_)
    for a, b in itertools.combinations(class_values, 2):
        ia, ib = class_values.index(a), class_values.index(b)
        diffs = score_coefs[ia] - score_coefs[ib]
        intercept_diff = float(score_intercepts[ia] - score_intercepts[ib])
        equation_rhs = _linear_equation_lhs(
            diffs, lda_feature_names, intercept_diff, lhs="boundary"
        ).split(" = ", 1)[1] + " = 0"
        lda_boundary_rows.append({
            "Sector": sector,
            "Boundary": f"Regime {int(a)+1} vs Regime {int(b)+1}",
            "k": selected_k,
            "Feature_space": space_label(selected_space),
            "Equation_coordinates": "original selected-feature units (unstandardized)",
            "LDA_pairwise_boundary_equation": equation_rhs,
            "Soft_boundary_definition": (
                f"LDA max posterior < {SOFT_POSTERIOR_THRESHOLD:.2f} or "
                f"top-two margin < {SOFT_MARGIN_THRESHOLD:.2f}"
            ),
        })

    soft_boundary_events = []
    for (year, hour), block in assignable.groupby(["Year", "Hour"]):
        by_doy = block.drop_duplicates("DOY").set_index("DOY").sort_index()
        for doy in range(1, 365):
            if doy not in by_doy.index or (doy + 1) not in by_doy.index:
                continue
            row_a, row_b = by_doy.loc[doy], by_doy.loc[doy + 1]
            if pd.isna(row_a["Regime"]) or pd.isna(row_b["Regime"]):
                continue
            regime_a, regime_b = int(row_a["Regime"]), int(row_b["Regime"])
            if regime_a == regime_b:
                continue
            soft_boundary_events.append({
                "Sector": sector,
                "Year": int(year),
                "Hour": int(hour),
                "Sample_Time_IST": HOUR_TIME_LABELS[int(hour)],
                "From_Regime": f"Regime {regime_a+1}",
                "To_Regime": f"Regime {regime_b+1}",
                "Boundary_DOY_midpoint": float(doy) + 0.5,
                "Boundary_is_soft_or_ambiguous": bool(
                    row_a["Soft_Boundary_Ambiguous"] or row_b["Soft_Boundary_Ambiguous"]
                ),
                "LDA_probability_before": float(row_a["LDA_Max_Probability"]),
                "LDA_probability_after": float(row_b["LDA_Max_Probability"]),
            })

    model = {
        "space": selected_space,
        "k": selected_k,
        "k_selection_method": "dynamic_inertia_elbow",
        "knee_curve_type": curve_type,
        "knee_curve_direction": curve_direction,
        "knee_value": float(knee_locator.knee),
        "knee_sensitivity": KNEE_SENSITIVITY,
        "knee_locator": knee_locator,
        "k_sweep": sweep_df,
        "scaler": scaler,
        "kmeans": kmeans,
        "label_map": label_map,
        "lda": lda,
        "train": train,
        "assigned": assignable,
        "severity": severity,
        "n_train": len(train),
        "cluster_counts": final_counts,
    }
    print(
        f"[Parallel] {sector}: selected K={selected_k} by inertia elbow "
        f"(auto shape={curve_type}, direction={curve_direction}); "
        f"minimum cluster={int(final_counts.min())}"
    )
    return {
        "model": model,
        "k_sweep": sweep_df,
        "label_frame": label_frame,
        "lda_equation_rows": lda_equation_rows,
        "lda_boundary_rows": lda_boundary_rows,
        "soft_boundary_events": soft_boundary_events,
    }


print(f"\n[Parallel] Fitting final KMeans/LDA models across {len(SECTORS)} sectors...")
sector_fit_results = {}
with threadpool_limits(limits=1):
    with ThreadPoolExecutor(max_workers=MAX_SECTOR_WORKERS) as executor:
        futures = {executor.submit(_fit_final_sector_model, sector): sector for sector in SECTORS}
        for future in as_completed(futures):
            sector = futures[future]
            sector_fit_results[sector] = future.result()

final_models = {sector: sector_fit_results[sector]["model"] for sector in SECTORS}
selected_k_sweeps = [sector_fit_results[sector]["k_sweep"] for sector in SECTORS]
label_long_frames = [sector_fit_results[sector]["label_frame"] for sector in SECTORS]
lda_equation_rows = [
    row for sector in SECTORS for row in sector_fit_results[sector]["lda_equation_rows"]
]
lda_boundary_rows = [
    row for sector in SECTORS for row in sector_fit_results[sector]["lda_boundary_rows"]
]
soft_boundary_events = [
    row for sector in SECTORS for row in sector_fit_results[sector]["soft_boundary_events"]
]

selected_k_sweep_df = pd.concat(selected_k_sweeps, ignore_index=True)
selected_k_sweep_df.to_csv(OUT_DIR / "selected_spaces_k_sweep.csv", index=False)

final_selection_rows = []
for sector in SECTORS:
    model = final_models[sector]
    selected_metric = model["k_sweep"].loc[model["k_sweep"]["k"] == model["k"]].iloc[0]
    base = selected_spaces_df.loc[selected_spaces_df["Sector"] == sector].iloc[0].to_dict()
    base.update({
        "Selected_k_by_inertia_elbow": model["k"],
        "K_selection_method": model["k_selection_method"],
        "Auto_detected_inertia_curve_shape": model["knee_curve_type"],
        "Auto_detected_inertia_curve_direction": model["knee_curve_direction"],
        "KneeLocator_value": model["knee_value"],
        "KneeLocator_sensitivity": model["knee_sensitivity"],
        "Inertia_at_selected_k": float(selected_metric["inertia"]),
        "silhouette_at_selected_k": float(selected_metric["silhouette"]),
        "CH_at_selected_k": float(selected_metric["calinski_harabasz"]),
        "DB_at_selected_k": float(selected_metric["davies_bouldin"]),
        "diagnostic_composite_score_at_selected_k": float(selected_metric["composite_k_score"]),
        "smallest_cluster_n_at_selected_k": int(selected_metric["smallest_cluster_n"]),
        "minimum_cluster_size_required": MIN_CLUSTER_SIZE,
        "smallest_cluster_pct_at_selected_k": float(selected_metric["smallest_cluster_pct"]),
        "selected_k_passes_cluster_size_guard": bool(selected_metric["eligible_cluster_size"]),
        "k_selection_fallback_used": False,
        "Final_model_training_rows": model["n_train"],
    })
    final_selection_rows.append(base)

final_selection_df = pd.DataFrame(final_selection_rows)
final_selection_df.to_csv(OUT_DIR / "final_sector_model_selection.csv", index=False)

lda_equations_df = pd.DataFrame(lda_equation_rows)
lda_boundaries_df = pd.DataFrame(lda_boundary_rows)
labels_long_df = pd.concat(label_long_frames, ignore_index=True)
transition_events_df = pd.DataFrame(soft_boundary_events)

if not transition_events_df.empty:
    transition_summary_df = (
        transition_events_df
        .groupby(["Sector", "Hour", "Sample_Time_IST", "From_Regime", "To_Regime"], as_index=False)
        .agg(
            n_transition_events=("Boundary_DOY_midpoint", "size"),
            median_boundary_DOY=("Boundary_DOY_midpoint", "median"),
            q25_boundary_DOY=("Boundary_DOY_midpoint", lambda x: x.quantile(0.25)),
            q75_boundary_DOY=("Boundary_DOY_midpoint", lambda x: x.quantile(0.75)),
            min_boundary_DOY=("Boundary_DOY_midpoint", "min"),
            max_boundary_DOY=("Boundary_DOY_midpoint", "max"),
            soft_or_ambiguous_events=("Boundary_is_soft_or_ambiguous", "sum"),
            mean_LDA_probability_before=("LDA_probability_before", "mean"),
            mean_LDA_probability_after=("LDA_probability_after", "mean"),
        )
        .sort_values(["Sector", "Hour", "median_boundary_DOY"])
    )
else:
    transition_summary_df = pd.DataFrame()

lda_equations_df.to_csv(OUT_DIR / "regime_lda_score_equations.csv", index=False)
lda_boundaries_df.to_csv(OUT_DIR / "regime_lda_pairwise_soft_boundary_equations.csv", index=False)
labels_long_df.to_csv(OUT_DIR / "regime_labels_by_sector_year_doy_hour.csv", index=False)
transition_events_df.to_csv(OUT_DIR / "regime_transition_events.csv", index=False)
transition_summary_df.to_csv(OUT_DIR / "regime_soft_boundary_summary.csv", index=False)


# ==============================================================================
# SECTION 19: PER-K METRICS, CLUSTER-SIZE GUARD & DYNAMIC INERTIA ELBOW AUDIT
# ==============================================================================
k_table_csv = OUT_DIR / "pollution_regime_k_selection_diagnostics.csv"
k_table_png = OUT_DIR / "pollution_regime_k_selection_diagnostics.png"
elbow_plot_png = OUT_DIR / "pollution_regime_inertia_elbow_diagnostics.png"
elbow_plot_svg = OUT_DIR / "pollution_regime_inertia_elbow_diagnostics.svg"

k_table_columns = [
    "Sector", "feature_space", "k", "inertia", "smallest_cluster_n",
    "largest_cluster_n", "smallest_cluster_pct", "min_cluster_size_required",
    "eligible_cluster_size", "silhouette", "calinski_harabasz", "davies_bouldin",
    "silhouette_minmax_score", "ch_minmax_score", "db_inverse_minmax_score",
    "composite_k_score", "eligible_for_knee", "selected_by_knee",
    "knee_curve_type", "knee_curve_direction", "knee_status", "metric_error",
]
k_table_df = (
    selected_k_sweep_df[k_table_columns]
    .sort_values(["Sector", "k"])
    .reset_index(drop=True)
)
k_table_df.to_csv(k_table_csv, index=False)

fig, axes = plt.subplots(1, 3, figsize=(28, 8.0))
for ax, sector in zip(axes, SECTORS):
    sub = k_table_df[k_table_df["Sector"] == sector].sort_values("k").copy()
    model = final_models[sector]
    chosen_k = int(model["k"])
    rows = []
    for _, row in sub.iterrows():
        def _fmt(value, digits=3):
            return f"{float(value):.{digits}f}" if pd.notna(value) and np.isfinite(float(value)) else "—"
        rows.append([
            str(int(row["k"])),
            _fmt(row["inertia"], 1),
            str(int(row["smallest_cluster_n"])) if pd.notna(row["smallest_cluster_n"]) else "—",
            "PASS" if bool(row["eligible_cluster_size"]) else "FAIL",
            _fmt(row["silhouette"]),
            _fmt(row["calinski_harabasz"], 1),
            _fmt(row["davies_bouldin"]),
            _fmt(row["composite_k_score"]),
            "ELBOW" if bool(row["selected_by_knee"]) else "",
        ])
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["k", "Inertia", "Min. n", ">3 guard", "Sil.", "CH", "DB", "Diagnostic composite", "Knee"],
        cellLoc="center", colLoc="center", loc="center",
        colWidths=[0.045, 0.13, 0.075, 0.075, 0.075, 0.09, 0.075, 0.14, 0.075],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.3)
    table.scale(1.0, 1.55)
    for (ri, ci), cell in table.get_celld().items():
        cell.set_edgecolor("#C8C8C8")
        if ri == 0:
            cell.set_facecolor("#EAF1F8")
            cell.set_text_props(weight="bold")
        else:
            row = sub.iloc[ri - 1]
            if int(row["k"]) == chosen_k:
                cell.set_facecolor("#DDEED8")
                cell.set_text_props(weight="bold")
            elif not bool(row["eligible_cluster_size"]):
                cell.set_facecolor("#EEEEEE")
    ax.set_title(
        f"{sector}\n{space_label(model['space'])}\n"
        f"Selected K={chosen_k} | auto {model['knee_curve_type']} / {model['knee_curve_direction']}",
        fontsize=10.5, fontweight="bold", pad=14,
    )

fig.suptitle(
    "Per-k clustering diagnostics after dominant feature-space selection",
    fontsize=15, fontweight="bold", y=0.985,
)
fig.text(
    0.5, 0.91,
    "K is selected ONLY by the inertia elbow using automatically detected curve shape and direction. "
    "Silhouette, CH, DB and their equal-weight normalised composite are diagnostics only.\n"
    "Eligibility requires every cluster to contain at least 4 observations; no ineligible-K fallback is allowed.",
    ha="center", va="center", fontsize=9.0, linespacing=1.45,
)
fig.subplots_adjust(left=0.02, right=0.99, top=0.79, bottom=0.08, wspace=0.13)
fig.savefig(k_table_png, dpi=300, bbox_inches="tight", pad_inches=0.12, facecolor="white")
plt.show()
print(f"\nPer-k diagnostic table saved: {k_table_csv.resolve()}")
print(f"Per-k diagnostic table figure saved: {k_table_png.resolve()}")

# Separate inertia curve figure: this is the direct audit of the selected elbow.
fig, axes = plt.subplots(1, 3, figsize=(19, 5.8), sharey=False)
for ax, sector in zip(axes, SECTORS):
    model = final_models[sector]
    sweep = model["k_sweep"].sort_values("k")
    eligible = sweep[sweep["eligible_for_knee"]]
    ax.plot(
        eligible["k"].to_numpy(dtype=int), eligible["inertia"].to_numpy(dtype=float),
        marker="o", linewidth=1.8, markersize=6, label="Eligible inertia",
    )
    selected_row = eligible.loc[eligible["k"].eq(model["k"])].iloc[0]
    ax.scatter(
        [model["k"]], [selected_row["inertia"]], marker="*", s=180,
        edgecolor="black", linewidth=0.8, zorder=5, label=f"Selected elbow K={model['k']}",
    )
    ax.annotate(
        f"K={model['k']}",
        (model["k"], selected_row["inertia"]),
        xytext=(7, 9), textcoords="offset points", fontsize=9, fontweight="bold",
    )
    ax.set_title(
        f"{sector}\n{space_label(model['space'])}\n"
        f"Auto: {model['knee_curve_type']} / {model['knee_curve_direction']}",
        fontsize=10.5, fontweight="bold",
    )
    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("KMeans inertia (within-cluster SSE)")
    ax.set_xticks(eligible["k"].to_numpy(dtype=int))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
fig.suptitle(
    "Dynamic inertia-elbow selection after dominant feature-space identification",
    fontsize=14, fontweight="bold", y=1.02,
)
fig.tight_layout()
fig.savefig(elbow_plot_png, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(elbow_plot_svg, bbox_inches="tight", facecolor="white")
plt.show()
print(f"Dynamic inertia-elbow diagnostic saved: {elbow_plot_png.resolve()}")
print(f"Dynamic inertia-elbow vector figure saved: {elbow_plot_svg.resolve()}")

# ==============================================================================
# SECTION 20: DECREASING AVERAGE COMPOSITE SCORE PLOT (DOMINANT SPACE SELECTION)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(22, 8.8))
for ax, sector in zip(axes, SECTORS):
    # Top 10 ranked spaces in decreasing order from top to bottom of the horizontal bar chart
    top = ranked_spaces_by_sector[sector].head(10).copy()
    top["rank"] = np.arange(1, len(top) + 1)
    top["display_label"] = [f"#{r}: {sp}" for r, sp in zip(top["rank"], top["feature_space"])]
    top_plot = top.sort_values("composite_space_score", ascending=True).reset_index(drop=True)

    bar_colors = ["#1B7837" if r == 1 else "#24557A" for r in top_plot["rank"]]
    bars = ax.barh(
        top_plot["display_label"],
        top_plot["composite_space_score"],
        color=bar_colors,
        alpha=0.95,
        edgecolor="white",
    )

    # Annotate exact average composite score on each bar
    max_score = float(top_plot["composite_space_score"].max()) if len(top_plot) else 1.0
    ax.set_xlim(0, min(1.05, max_score * 1.16))
    for bar, score_val in zip(bars, top_plot["composite_space_score"]):
        ax.text(
            bar.get_width() + 0.008,
            bar.get_y() + bar.get_height() / 2.0,
            f"{score_val:.3f}",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#111111",
        )

    selected_label = space_label(selected_spaces[sector])
    ax.set_title(f"{sector}\nWinner (#1): {selected_label}", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Mean composite min–max score across eligible k values (decreasing #1 → #10)", fontsize=9.5)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="x", alpha=0.25)

fig.suptitle(
    "Dominant pollution-space selection: decreasing average composite score across top candidate spaces\n"
    "(Equal-weight mean of min–max Silhouette + Calinski–Harabasz + reversed Davies–Bouldin across eligible k=2..8)",
    fontsize=14.5,
    fontweight="bold",
    y=1.02,
)
fig.tight_layout()
dom_candidates_png = OUT_DIR / "pollution_dominant_space_candidates.png"
fig.savefig(dom_candidates_png, dpi=300, bbox_inches="tight", facecolor="white")
plt.show()
print(f"Decreasing average composite score plot saved: {dom_candidates_png.resolve()}")


# ==============================================================================
# SECTION 24: COMPACT TOP-8 DOMINANT SPACE SELECTION AUDIT TABLE FIGURE
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(22, 8.5))
for ax, sector in zip(axes, SECTORS):
    top = ranked_spaces_by_sector[sector].head(8).copy().reset_index(drop=True)
    table_data = []
    for idx_r, row in top.iterrows():
        table_data.append([
            f"#{idx_r+1}: {row['feature_space']}",
            f"{row['composite_space_score']:.3f}",
            f"{row['mean_silhouette_eligible_k']:.3f}",
            f"{row['mean_CH_eligible_k']:.1f}",
            f"{row['mean_DB_eligible_k']:.3f}",
            f"{row['mean_smallest_cluster_pct_eligible_k']:.1f}%",
        ])
    ax.axis("off")
    tbl = ax.table(
        cellText=table_data,
        colLabels=["Feature space (decreasing rank)", "Avg Score", "Mean sil.", "Mean CH", "Mean DB", "Mean min-cluster"],
        cellLoc="center", colLoc="center", loc="center",
        colWidths=[0.42, 0.10, 0.10, 0.12, 0.10, 0.14],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.2)
    tbl.scale(1.0, 1.55)
    for (ri, ci), cell in tbl.get_celld().items():
        cell.set_edgecolor("#C8C8C8")
        if ri == 0:
            cell.set_facecolor("#EAF1F8")
            cell.set_text_props(weight="bold")
        elif ri == 1:
            cell.set_facecolor("#DDEED8")
            cell.set_text_props(weight="bold")
    ax.set_title(f"{sector}: top 8 candidate spaces (decreasing score)", fontsize=11, fontweight="bold", pad=12)

fig.suptitle(
    "Dominant space selection audit: decreasing min–max composite of Silhouette, Calinski–Harabasz and reversed Davies–Bouldin",
    fontsize=14, fontweight="bold", y=0.99,
)
fig.tight_layout(rect=[0, 0, 1, 0.95])
dom_table_png = OUT_DIR / "pollution_dominant_space_selection_table.png"
fig.savefig(dom_table_png, dpi=300, bbox_inches="tight", facecolor="white")
plt.show()


# ==============================================================================
# SECTION 21: 3 SECTORS × 5 SAMPLE INTERVALS REGIME HEATMAP
# ==============================================================================
nrows, ncols = len(SAMPLE_HOURS), len(SECTORS)
fig, axes = plt.subplots(
    nrows, ncols, figsize=(25, 13.6), sharex=True, sharey=True, gridspec_kw={"hspace": 0.11, "wspace": 0.08}
)

for col_idx, sector in enumerate(SECTORS):
    model = final_models[sector]
    k = model["k"]
    sector_labels = labels_long_df[labels_long_df["Sector"] == sector].copy()
    cmap_reg = ListedColormap(REGIME_COLORS[:k])
    cmap_reg.set_bad(MISSING_COLOR)

    for row_idx, hour in enumerate(SAMPLE_HOURS):
        ax = axes[row_idx, col_idx]
        subset = sector_labels[sector_labels["Hour"] == hour]
        grid = np.full((len(STUDY_YEARS), 365), np.nan, dtype=float)
        soft_grid = np.zeros((len(STUDY_YEARS), 365), dtype=bool)

        for yi, year in enumerate(STUDY_YEARS):
            for _, r in subset[subset["Year"] == year].iterrows():
                doy = int(r["DOY"])
                if 1 <= doy <= 365 and pd.notna(r["Regime"]):
                    grid[yi, doy - 1] = int(r["Regime"])
                    soft_grid[yi, doy - 1] = bool(r["Soft_Boundary_Ambiguous"])

        ax.imshow(
            np.ma.masked_invalid(grid), origin="upper", aspect="auto", interpolation="nearest",
            cmap=cmap_reg, vmin=-0.5, vmax=k - 0.5, extent=(0.5, 365.5, len(STUDY_YEARS) - 0.5, -0.5)
        )
        soft_y, soft_x = np.where(soft_grid)
        if len(soft_x):
            ax.scatter(soft_x + 1, soft_y, s=3.5, marker=".", color=SOFT_DOT_COLOR, linewidths=0, alpha=0.82, zorder=3)

        ax.set_xlim(0.5, 365.5)
        ax.set_ylim(len(STUDY_YEARS) - 0.5, -0.5)
        ax.set_yticks(range(len(STUDY_YEARS)))
        ax.set_yticklabels([])
        for year_row, year_value in enumerate(STUDY_YEARS):
            ax.text(
                4.0, year_row, str(year_value), ha="left", va="center", fontsize=7.2, fontweight="bold",
                color="#202020", bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.88), zorder=5
            )
        if col_idx == 0:
            ax.set_ylabel(SAMPLE_TIME_LABELS[hour], fontsize=9, fontweight="bold", labelpad=11)

        ax.set_xticks([1, 60, 120, 180, 240, 300, 365])
        if row_idx == nrows - 1:
            ax.set_xticklabels(["1", "60", "120", "180", "240", "300", "365"], fontsize=8)
            ax.set_xlabel("Day of year (DOY)", fontsize=9)
        else:
            ax.set_xticklabels([])
        ax.tick_params(axis="both", length=0)
        if row_idx == 0:
            ax.set_title(f"{sector}\nk={k} | {space_label(model['space'])}", fontsize=10.5, fontweight="bold", pad=9)

fig.subplots_adjust(left=0.055, right=0.99, top=0.90, bottom=0.205, hspace=0.12, wspace=0.08)

for col_idx, sector in enumerate(SECTORS):
    k = final_models[sector]["k"]
    handles = [mpatches.Patch(facecolor=REGIME_COLORS[i], edgecolor="white", label=f"Regime {i + 1}") for i in range(k)]
    handles.extend([
        mpatches.Patch(facecolor=MISSING_COLOR, edgecolor="#888888", label="Missing"),
        Line2D([0], [0], marker=".", linestyle="None", color=SOFT_DOT_COLOR, markersize=6, label="Soft boundary"),
    ])
    col_pos = axes[0, col_idx].get_position()
    center_x = col_pos.x0 + col_pos.width / 2
    fig.text(center_x, 0.135, f"{sector} regime key", ha="center", va="center", fontsize=9, fontweight="bold")
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(center_x, 0.065), bbox_transform=fig.transFigure,
        ncol=2, fontsize=8, frameon=False
    )

fig.suptitle("Hourly-trained pollution regimes by day of year (2022–2024; five times displayed)", fontsize=16, fontweight="bold", y=0.985)
fig.text(
    0.5, 0.952,
    "Models, feature-space search and k selection use all available hourly observations (00:00–23:00 IST); this static figure displays 00:00, 05:00, 10:00, 15:00 and 20:00.",
    ha="center", va="center", fontsize=9.0,
)
fig.savefig(OUT_DIR / "pollution_regimes_3sectors_5times_2022-2024.png", dpi=300, bbox_inches="tight", pad_inches=0.10)
plt.show()


# ==============================================================================
# SECTION 22: EXPORT THREE 24-HOUR DIURNAL REGIME GIFS
# ==============================================================================
GIF_OUT_DIR = OUT_DIR / "diurnal_regime_gifs"
GIF_OUT_DIR.mkdir(parents=True, exist_ok=True)
GIF_FRAME_DURATION_MS = 1500
GIF_DPI = 120


def render_diurnal_regime_frame(sector: str, hour: int) -> Image.Image:
    model = final_models[sector]
    k = int(model["k"])
    sector_labels = labels_long_df.loc[(labels_long_df["Sector"] == sector) & (labels_long_df["Hour"] == hour)]

    grid = np.full((len(STUDY_YEARS), 365), np.nan, dtype=float)
    soft_grid = np.zeros((len(STUDY_YEARS), 365), dtype=bool)

    for yi, year in enumerate(STUDY_YEARS):
        for row in sector_labels.loc[sector_labels["Year"] == year].itertuples(index=False):
            doy = int(row.DOY)
            if 1 <= doy <= 365 and pd.notna(row.Regime):
                grid[yi, doy - 1] = int(row.Regime)
                soft_grid[yi, doy - 1] = bool(row.Soft_Boundary_Ambiguous)

    cmap_reg = ListedColormap(REGIME_COLORS[:k])
    cmap_reg.set_bad(MISSING_COLOR)
    fig, ax = plt.subplots(figsize=(13, 4.8), dpi=GIF_DPI)
    ax.imshow(
        np.ma.masked_invalid(grid), origin="upper", aspect="auto", interpolation="nearest",
        cmap=cmap_reg, vmin=-0.5, vmax=k - 0.5, extent=(0.5, 365.5, len(STUDY_YEARS) - 0.5, -0.5)
    )
    soft_y, soft_x = np.where(soft_grid)
    if len(soft_x):
        ax.scatter(soft_x + 1, soft_y, s=3.5, marker=".", color=SOFT_DOT_COLOR, linewidths=0, alpha=0.82, zorder=3)

    ax.set_xlim(0.5, 365.5)
    ax.set_ylim(len(STUDY_YEARS) - 0.5, -0.5)
    ax.set_yticks(range(len(STUDY_YEARS)))
    ax.set_yticklabels([str(y) for y in STUDY_YEARS], fontsize=10)
    ax.set_ylabel("Year", fontsize=10)
    doy_ticks = [1, 60, 120, 182, 244, 305, 365]
    ax.set_xticks(doy_ticks)
    ax.set_xticklabels([str(v) for v in doy_ticks], fontsize=9)
    ax.set_xlabel("Day of year (DOY)", fontsize=10)
    ax.tick_params(axis="both", length=0)
    ax.set_title(
        f"{sector}: pollution regimes ({space_label(model['space'])})\n"
        f"{HOUR_TIME_LABELS[hour]}  •  Hour {hour + 1} of 24  •  k={k}",
        fontsize=14, fontweight="bold", pad=11
    )

    legend_handles = [mpatches.Patch(facecolor=REGIME_COLORS[i], edgecolor="white", label=f"Regime {i + 1}") for i in range(k)]
    legend_handles.extend([
        mpatches.Patch(facecolor=MISSING_COLOR, edgecolor="#888888", label="Missing"),
        Line2D([0], [0], marker=".", linestyle="None", color=SOFT_DOT_COLOR, markersize=6, label="Soft boundary"),
    ])
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=min(k + 2, 5), frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.78, bottom=0.27)
    fig.canvas.draw()
    frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()).convert("RGB")
    plt.close(fig)
    return frame


diurnal_gif_paths = []
for sector in SECTORS:
    print(f"Creating all-hour diurnal GIF: {sector}")
    frames = [render_diurnal_regime_frame(sector, hour) for hour in ALL_HOURS]
    safe_sector = sector.lower().replace(" ", "_")
    gif_path = GIF_OUT_DIR / f"{safe_sector}_diurnal_pollution_regimes_24h_2022-2024.gif"
    frames[0].save(
        gif_path, save_all=True, append_images=frames[1:], duration=GIF_FRAME_DURATION_MS, loop=0, disposal=2, optimize=False
    )
    diurnal_gif_paths.append(gif_path)
    print(
        f"  Saved {gif_path.resolve()} | {len(frames)} frames | "
        f"{GIF_FRAME_DURATION_MS} ms/frame | {len(frames) * GIF_FRAME_DURATION_MS / 1000:.1f} seconds per loop"
    )
    frames.clear()


# ==============================================================================
# SECTION 23: LDA REGIME-SCORE EQUATION TABLE & PNG
# ==============================================================================
lda_table_df = lda_equations_df.copy()
if not lda_table_df.empty:
    sector_order = {s: i for i, s in enumerate(SECTORS)}
    lda_table_df["_sector_order"] = lda_table_df["Sector"].map(sector_order)
    lda_table_df["_regime_order"] = lda_table_df["Regime"].str.extract(r"(\d+)").astype(int)
    lda_table_df = lda_table_df.sort_values(["_sector_order", "_regime_order"]).drop(columns=["_sector_order", "_regime_order"]).reset_index(drop=True)

    print("\nLDA discriminant score equation for every selected regime:")
    display(lda_table_df[["Sector", "Regime", "k", "Feature_space", "Equation_coordinates", "LDA_score_equation"]])

    table_rows, max_line_count = [], []
    for _, row in lda_table_df.iterrows():
        eq_wrap = fill(str(row["LDA_score_equation"]), width=58, break_long_words=False, break_on_hyphens=False)
        table_rows.append([row["Sector"], row["Regime"], str(int(row["k"])), row["Feature_space"], eq_wrap])
        max_line_count.append(eq_wrap.count("\n") + 1)

    table_fig_height = max(5.8, 1.55 + 0.57 * sum(max_line_count))
    fig, ax = plt.subplots(figsize=(22, table_fig_height))
    ax.axis("off")
    tbl = ax.table(
        cellText=table_rows,
        colLabels=["Sector", "Regime", "k", "Selected feature space", "LDA score equation (original feature units)"],
        cellLoc="left", colLoc="center", colWidths=[0.105, 0.075, 0.045, 0.205, 0.57], loc="center", bbox=[0.0, 0.0, 1.0, 0.89],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.2)
    tbl.scale(1.0, 1.65)
    for (row_i, col_i), cell in tbl.get_celld().items():
        cell.set_edgecolor("#BBBBBB")
        if row_i == 0:
            cell.set_text_props(weight="bold", color="black")
            cell.set_facecolor("#EAF1F8")
        elif col_i == 4:
            cell.set_text_props(fontfamily="monospace", fontsize=7.8)

    fig.suptitle("Regime-wise LDA score equations across the three sectors", fontsize=14, fontweight="bold", y=0.985)
    fig.savefig(OUT_DIR / "pollution_regime_lda_score_equations_table.png", dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.show()


# ==============================================================================
# SECTION 25: FINAL VALIDATION & SUMMARY
# ==============================================================================
print("\nFINAL SECTOR-WISE MODEL SELECTION")
display(final_selection_df[[
    "Sector", "feature_space", "composite_space_score",
    "Selected_k_by_inertia_elbow", "Auto_detected_inertia_curve_shape",
    "Auto_detected_inertia_curve_direction", "Inertia_at_selected_k",
    "silhouette_at_selected_k", "CH_at_selected_k", "DB_at_selected_k",
    "diagnostic_composite_score_at_selected_k", "smallest_cluster_n_at_selected_k",
    "minimum_cluster_size_required", "selected_k_passes_cluster_size_guard",
    "Final_model_training_rows"
]].round(4))

print("\nOUTPUTS SAVED IN:", OUT_DIR.resolve())
for p in sorted(OUT_DIR.iterdir()):
    if p.is_file():
        print(f"  {p.name:55s} {p.stat().st_size / 1024:9.1f} KB")