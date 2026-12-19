#!/usr/bin/env python3
"""MODULE 6 — SPATIAL RADIUS OF CLIMATE INTERPOLATION
Purpose: quantify the spatial distance over which detrended annual temperature/rainfall series retain detectable dependence.
Inputs: sampled location metadata and per-location hourly ERA5 CSVs; annual master CSV is built automatically if absent.
Outputs: annual master/cache and coverage audit when built; spatial-radius estimates, diagnostics and figures under SPATIAL_RADIUS_OUT (run-specific when launched).
Method: daily mean temperature and daily-summed precipitation; annual metrics accepted at >=90% nonmissing resampled-day coverage (the raw-data builder does not enforce 24 finite hourly bins per day); remove location-specific exact Sen/Theil trend and median intercept; calculate biased distance correlation; compare against a 95th-percentile independent-series null threshold; summarize by 50-km distance bins with deterministic pair subsampling.
Execution/dependency: independent raw-data branch. Elevation labels use <300 m, 300–1200 m inclusive, and >1200 m, matching Module 2.

SOURCE MODULE DESCRIPTION
-------------------------
Pan-India spatial radius of interpolation using dcor.

Study period : 1981–2025 (45 annual values)
Inputs       : sampled_1000_locations.csv and extracted_csvs/<location>.csv
Annual cache : YEARLY_CSV, directed into the Module 6 output folder by the launcher
Outputs      : SPATIAL_RADIUS_OUT (run-specific module_6_spatial_radius/)

This script does not depend on notebook globals or Sections 0–6 being imported.
When the annual master CSV is absent, it builds it from the per-location hourly ERA5
files in extracted_csvs, using daily mean temperature and daily-summed precipitation,
then annual mean temperature and annual total precipitation. Source timestamps are
used directly as already-IST values; no timezone shift is applied.
It uses the same robust detrending approach as the earlier Section's implementation:
location-specific exact Sen/Theil slopes and median intercepts are removed from annual
series before pairwise distance correlation. The remaining method uses biased distance
correlation, a 95th-percentile independent-series null threshold, 50-km distance bins,
and deterministic pair subsampling.

Environment overrides:
  CLIMATOLOGY_WORKSPACE : project root (default /home/administrator/pg_era5_workspace)
  CLIMATOLOGY_LOCS_CSV  : location metadata CSV
  CLIMATOLOGY_DATA_DIR  : raw per-location hourly CSV directory (default WORKSPACE/extracted_csvs)
  YEARLY_CSV            : annual master CSV (built from raw inputs if absent)
  AUTO_BUILD_YEARLY_MASTER : 1/0; default 1
  REBUILD_YEARLY_MASTER : 1/0; default 0
  MIN_ANNUAL_DAY_COVERAGE : valid daily coverage required for each annual metric (default 0.90)
  SPATIAL_RADIUS_OUT    : output directory
  CLIMATE_N_JOBS        : number of pairwise dcor workers (default CPU count - 2)
  SPATIAL_SHOW_PLOTS    : set to 1/true/yes to call plt.show() after saving
"""
# -*- coding: utf-8 -*-


from __future__ import annotations

import json
import os
import warnings
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

try:
    import dcor
except ImportError as exc:
    raise ImportError(
        "The spatial-radius module requires the 'dcor' package. Install it in the "
        "active environment with: pip install dcor"
    ) from exc

warnings.filterwarnings("ignore", category=FutureWarning)

# ==============================================================================
# 1. EXPLICIT, STANDALONE PATHS
# ==============================================================================
WORKSPACE = Path(os.environ.get(
    "CLIMATOLOGY_WORKSPACE",
    "/home/administrator/pg_era5_workspace",
)).expanduser().resolve()

LOCS_PATH = Path(os.environ.get(
    "CLIMATOLOGY_LOCS_CSV",
    str(WORKSPACE / "sampled_1000_locations.csv"),
)).expanduser().resolve()

# Raw hourly ERA5 files are the authoritative source for building annual metrics.
DATA_DIR = Path(os.environ.get(
    "CLIMATOLOGY_DATA_DIR", str(WORKSPACE / "extracted_csvs")
)).expanduser().resolve()

# The annual master is an intermediate product: build it automatically from DATA_DIR
# when it does not exist. The study itself remains strictly 1981–2025 (45 years).
YEARLY_CSV = Path(os.environ.get(
    "YEARLY_CSV",
    str(WORKSPACE / "new_run" / "module_6_spatial_radius" / "yearly_time_series_1981_2025.csv"),
)).expanduser().resolve()
AUTO_BUILD_YEARLY_MASTER = os.environ.get("AUTO_BUILD_YEARLY_MASTER", "1").strip().lower() in {
    "1", "true", "yes", "y",
}
REBUILD_YEARLY_MASTER = os.environ.get("REBUILD_YEARLY_MASTER", "0").strip().lower() in {
    "1", "true", "yes", "y",
}
MIN_ANNUAL_DAY_COVERAGE = float(os.environ.get("MIN_ANNUAL_DAY_COVERAGE", "0.90"))

SPATIAL_OUT = Path(os.environ.get(
    "SPATIAL_RADIUS_OUT",
    str(WORKSPACE / "new_run" / "module_6_spatial_radius"),
)).expanduser().resolve()
SPATIAL_OUT.mkdir(parents=True, exist_ok=True)

N_JOBS = max(1, int(os.environ.get(
    "CLIMATE_N_JOBS",
    str(max(1, (os.cpu_count() or 2) - 2)),
)))
SHOW_PLOTS = os.environ.get("SPATIAL_SHOW_PLOTS", "0").strip().lower() in {
    "1", "true", "yes", "y",
}

# ==============================================================================
# 2. STUDY AND COMPUTATION SETTINGS
# ==============================================================================
START_YEAR = 1981
END_YEAR = 2025
EXPECTED_YEARS = np.arange(START_YEAR, END_YEAR + 1, dtype=int)

EARTH_R_KM = 6371.0088
NULL_PERCENTILE = 95
NULL_DRAWS = 2000
NULL_RANDOM_SEED = 0
DIST_BINS_KM = np.arange(0, 2001, 50, dtype=float)
MAX_PAIRS_OVERALL = 20_000
MAX_PAIRS_PER_ZONE = 8_000
MIN_LOCATIONS_PER_ZONE = 10
PAIR_RANDOM_SEED = 42

VARIABLES = ["Temperature", "Precipitation"]
ZONES = [
    "Coastal Plains (<300m)",
    "Deccan Plateau (300-1200m)",
    "Extreme Mountains (>1200m)",
]
ZONE_COLORS = {
    "Coastal Plains (<300m)": "skyblue",
    "Deccan Plateau (300-1200m)": "darkblue",
    "Extreme Mountains (>1200m)": "black",
}
ALL_INDIA_COLOR = "grey"

# ==============================================================================
# 3. INPUT NORMALIZATION AND VALIDATION
# ==============================================================================
def _clean_location_name(values: pd.Series) -> pd.Series:
    return (
        values.astype("string")
        .str.replace(".csv", "", regex=False)
        .str.strip()
        .str.lower()
    )


def _rename_first_available(df: pd.DataFrame, target: str, candidates: Iterable[str]) -> pd.DataFrame:
    """Rename the first matching source column to target, case-insensitively."""
    if target in df.columns:
        return df
    lookup = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        source = lookup.get(candidate.strip().lower())
        if source is not None:
            return df.rename(columns={source: target})
    return df


def _parse_source_time(series: pd.Series) -> pd.Series:
    """Parse source timestamps without timezone conversion (source is already IST)."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(series, unit="s", errors="coerce")
    # Numeric strings in exported source files are Unix seconds too.
    as_numeric = pd.to_numeric(series, errors="coerce")
    numeric_fraction = float(as_numeric.notna().mean()) if len(series) else 0.0
    if numeric_fraction >= 0.95:
        return pd.to_datetime(as_numeric, unit="s", errors="coerce")
    return pd.to_datetime(series, errors="coerce")


def _source_file_index(data_dir: Path) -> dict[str, Path]:
    """Index location CSVs by normalized filename stem."""
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Raw hourly input directory not found: {data_dir}\n"
            "Set CLIMATOLOGY_DATA_DIR to the directory containing per-location ERA5 CSVs."
        )
    indexed: dict[str, Path] = {}
    duplicates: list[str] = []
    for path in sorted(data_dir.glob("*.csv")):
        key = _clean_location_name(pd.Series([path.stem])).iloc[0]
        if pd.isna(key) or not str(key):
            continue
        if str(key) in indexed:
            duplicates.append(str(key))
            continue
        indexed[str(key)] = path
    if duplicates:
        print(f"[Annual builder] Duplicate normalized source filenames ignored: {len(duplicates)}")
    return indexed


def build_yearly_master(loc_df: pd.DataFrame) -> pd.DataFrame:
    """Build annual temperature/rainfall rows from the raw per-location hourly CSVs.

    Workflow matches the climate pipeline's daily aggregation:
      hourly temperature -> daily mean -> annual mean of daily means
      hourly precipitation -> daily sum -> annual sum of daily totals

    Feb 29 is retained in annual aggregation. No timezone offset or midpoint shift
    is introduced. A metric is retained only when its annual valid-day coverage
    reaches MIN_ANNUAL_DAY_COVERAGE; coverage is exported for transparent auditing.
    """
    if not (0.0 < MIN_ANNUAL_DAY_COVERAGE <= 1.0):
        raise ValueError("MIN_ANNUAL_DAY_COVERAGE must be in (0, 1].")

    source_index = _source_file_index(DATA_DIR)
    required_raw = {"temperature_2m_celsius", "precipitation_mm"}
    rows: list[dict] = []
    audit_rows: list[dict] = []
    missing_files: list[str] = []
    failed_files: list[tuple[str, str]] = []

    names = loc_df["name"].astype("string").str.replace(".csv", "", regex=False).str.strip()
    for name in names.dropna().drop_duplicates():
        name_clean = _clean_location_name(pd.Series([name])).iloc[0]
        src = source_index.get(str(name_clean))
        if src is None:
            missing_files.append(str(name))
            continue
        try:
            raw = pd.read_csv(src)
            raw = _rename_first_available(raw, "time", ["timestamp_ist", "timestamp", "datetime"])
            raw = _rename_first_available(raw, "temperature_2m_celsius", ["temperature_2m", "temperature", "temp_c"])
            raw = _rename_first_available(raw, "precipitation_mm", ["precipitation", "precip_mm", "rain_mm"])
            missing_cols = sorted(required_raw.difference(raw.columns))
            if "time" not in raw.columns or missing_cols:
                raise KeyError(
                    f"required columns missing (time plus {sorted(required_raw)}); "
                    f"available={raw.columns.tolist()}"
                )

            raw = raw[["time", "temperature_2m_celsius", "precipitation_mm"]].copy()
            raw["time"] = _parse_source_time(raw["time"])
            raw = raw.dropna(subset=["time"])
            raw["temperature_2m_celsius"] = pd.to_numeric(raw["temperature_2m_celsius"], errors="coerce")
            raw["precipitation_mm"] = pd.to_numeric(raw["precipitation_mm"], errors="coerce")
            raw = raw.replace([np.inf, -np.inf], np.nan)
            raw = raw.loc[raw["time"].dt.year.between(START_YEAR, END_YEAR)]
            if raw.empty:
                failed_files.append((str(name), f"no records in {START_YEAR}–{END_YEAR}"))
                continue

            raw = raw.set_index("time").sort_index()
            daily = raw.resample("D").agg({
                "temperature_2m_celsius": "mean",
                "precipitation_mm": lambda values: values.sum(min_count=1),
            })
            daily["Year"] = daily.index.year.astype(int)
            for year in EXPECTED_YEARS:
                year_daily = daily.loc[daily["Year"].eq(int(year))]
                calendar_days = 366 if pd.Timestamp(year=int(year), month=12, day=31).dayofyear == 366 else 365
                temp_valid = year_daily["temperature_2m_celsius"].dropna()
                rain_valid = year_daily["precipitation_mm"].dropna()
                temp_coverage = len(temp_valid) / calendar_days
                rain_coverage = len(rain_valid) / calendar_days
                temp_value = float(temp_valid.mean()) if temp_coverage >= MIN_ANNUAL_DAY_COVERAGE else np.nan
                rain_value = float(rain_valid.sum()) if rain_coverage >= MIN_ANNUAL_DAY_COVERAGE else np.nan
                rows.append({
                    "name": str(name),
                    "Year": int(year),
                    "Temperature": temp_value,
                    "Precipitation": rain_value,
                })
                audit_rows.append({
                    "name": str(name),
                    "Year": int(year),
                    "calendar_days": int(calendar_days),
                    "temperature_valid_days": int(len(temp_valid)),
                    "temperature_day_coverage": float(temp_coverage),
                    "precipitation_valid_days": int(len(rain_valid)),
                    "precipitation_day_coverage": float(rain_coverage),
                    "temperature_retained": bool(np.isfinite(temp_value)),
                    "precipitation_retained": bool(np.isfinite(rain_value)),
                    "source_file": str(src),
                })
        except Exception as exc:
            failed_files.append((str(name), f"{type(exc).__name__}: {exc}"))

    if not rows:
        examples = "; ".join(failed_files[:5])
        raise RuntimeError(
            f"Could not build any annual rows from {DATA_DIR}. "
            f"Missing source CSVs: {len(missing_files)}; failed files: {len(failed_files)}. "
            f"Examples: {examples}"
        )

    yearly_df = pd.DataFrame(rows)
    YEARLY_CSV.parent.mkdir(parents=True, exist_ok=True)
    yearly_df.to_csv(YEARLY_CSV, index=False, float_format="%.6f")
    audit_path = YEARLY_CSV.parent / "yearly_aggregation_coverage_audit_1981_2025.csv"
    pd.DataFrame(audit_rows).to_csv(audit_path, index=False, float_format="%.6f")

    print(f"[Annual builder] Raw data directory : {DATA_DIR}")
    print(f"[Annual builder] Locations in list  : {len(names.dropna().drop_duplicates()):,}")
    print(f"[Annual builder] Source files absent: {len(missing_files):,}")
    print(f"[Annual builder] Source files failed: {len(failed_files):,}")
    print(f"[Annual builder] Annual rows built  : {len(yearly_df):,}")
    print(f"[Annual builder] Saved annual master: {YEARLY_CSV}")
    print(f"[Annual builder] Saved coverage audit: {audit_path}")
    if missing_files:
        print("[Annual builder] Missing source examples: " + ", ".join(missing_files[:8]))
    if failed_files:
        print("[Annual builder] Failed source examples: " + "; ".join(f"{n}: {e}" for n, e in failed_files[:5]))
    return yearly_df


def load_dcor_annual_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load metadata and annual data, building the annual master from raw CSVs if needed."""
    if not LOCS_PATH.is_file():
        raise FileNotFoundError(f"Required location metadata file not found: {LOCS_PATH}")

    loc_df = pd.read_csv(LOCS_PATH)
    loc_df = _rename_first_available(loc_df, "lat", ["latitude"])
    loc_df = _rename_first_available(loc_df, "long", ["longitude", "lon", "lng"])
    loc_df = _rename_first_available(loc_df, "elevation_m", ["elevation", "elev_m", "elevation_meters", "altitude_m"])

    required_loc = {"name", "lat", "long", "elevation_m"}
    missing_loc = sorted(required_loc.difference(loc_df.columns))
    if missing_loc:
        raise KeyError(
            f"Location file {LOCS_PATH} is missing {missing_loc}. "
            f"Available columns: {loc_df.columns.tolist()}"
        )

    if REBUILD_YEARLY_MASTER or not YEARLY_CSV.is_file():
        if not AUTO_BUILD_YEARLY_MASTER and not REBUILD_YEARLY_MASTER:
            raise FileNotFoundError(
                f"Annual master file not found: {YEARLY_CSV}. "
                "Enable AUTO_BUILD_YEARLY_MASTER=1 or provide YEARLY_CSV."
            )
        print("[Annual builder] Rebuilding annual master from raw hourly source files..." if REBUILD_YEARLY_MASTER
              else "[Annual builder] Annual master is absent; calculating it from raw hourly source files...")
        build_yearly_master(loc_df)

    if not YEARLY_CSV.is_file():
        raise FileNotFoundError(f"Annual master generation did not create the expected file: {YEARLY_CSV}")

    yearly_df = pd.read_csv(YEARLY_CSV)
    yearly_df = _rename_first_available(yearly_df, "Year", ["year"])
    yearly_df = _rename_first_available(
        yearly_df, "Temperature",
        ["annual_mean_temp_C", "annual_mean_temperature_C", "annual_temp_C", "temperature"],
    )
    yearly_df = _rename_first_available(
        yearly_df, "Precipitation",
        ["annual_total_rain_mm", "annual_total_precipitation_mm", "annual_rain_mm", "precipitation"],
    )

    required_yearly = {"name", "Year", "Temperature", "Precipitation"}
    missing_yearly = sorted(required_yearly.difference(yearly_df.columns))
    if missing_yearly:
        raise KeyError(
            f"Annual file {YEARLY_CSV} is missing {missing_yearly}. "
            f"Available columns: {yearly_df.columns.tolist()}"
        )

    loc_df = loc_df.copy()
    yearly_df = yearly_df.copy()
    loc_df["name_clean"] = _clean_location_name(loc_df["name"])
    yearly_df["name_clean"] = _clean_location_name(yearly_df["name"])

    for col in ("lat", "long", "elevation_m"):
        loc_df[col] = pd.to_numeric(loc_df[col], errors="coerce")
    loc_df = loc_df.dropna(subset=["name_clean", "lat", "long", "elevation_m"])
    loc_df = loc_df.loc[
        np.isfinite(loc_df[["lat", "long", "elevation_m"]].to_numpy(dtype=float)).all(axis=1)
    ]
    duplicate_locs = int(loc_df["name_clean"].duplicated(keep="first").sum())
    if duplicate_locs:
        print(f"[Input audit] Removing {duplicate_locs} duplicate normalized location names; first row retained.")
    loc_df = loc_df.drop_duplicates(subset=["name_clean"], keep="first").set_index("name_clean")

    yearly_df["Year"] = pd.to_numeric(yearly_df["Year"], errors="coerce")
    for col in VARIABLES:
        yearly_df[col] = pd.to_numeric(yearly_df[col], errors="coerce")
    yearly_df = yearly_df.replace([np.inf, -np.inf], np.nan)
    yearly_df = yearly_df.dropna(subset=["name_clean", "Year"])
    yearly_df["Year"] = yearly_df["Year"].astype(int)
    yearly_df = yearly_df.loc[yearly_df["Year"].between(START_YEAR, END_YEAR)].copy()
    yearly_df = yearly_df.dropna(subset=VARIABLES).copy()

    if yearly_df.empty:
        raise ValueError(
            f"No valid annual Temperature/Precipitation rows remain for {START_YEAR}–{END_YEAR}."
        )

    # Require all 45 years globally. Completeness is enforced location-by-location
    # in build_series_matrix(), where every pair must share the same time span.
    years_found = sorted(yearly_df["Year"].unique().tolist())
    missing_years = sorted(set(EXPECTED_YEARS.tolist()).difference(years_found))
    if missing_years:
        raise ValueError(
            f"Annual master file does not contain the complete requested period. "
            f"Missing years: {missing_years}. Expected {START_YEAR}–{END_YEAR} (45 years)."
        )

    print(f"[Input] Workspace       : {WORKSPACE}")
    print(f"[Input] Raw hourly data : {DATA_DIR}")
    print(f"[Input] Locations       : {LOCS_PATH}")
    print(f"[Input] Annual master   : {YEARLY_CSV}")
    print(f"[Input] Output          : {SPATIAL_OUT}")
    print(f"[Input] Metadata rows   : {len(loc_df):,}")
    print(f"[Input] Annual rows     : {len(yearly_df):,}")
    print(f"[Input] Analysis years  : {years_found[0]}–{years_found[-1]} ({len(years_found)} years)")
    return loc_df, yearly_df
# 4. SPATIAL / STATISTICAL HELPERS
# ==============================================================================
def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorized great-circle distance in kilometres."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def zone_of(elevation_m):
    """Assign an elevation zone using the supplied study thresholds."""
    if not np.isfinite(elevation_m):
        return "Unknown"
    if elevation_m < 300:
        return ZONES[0]
    if elevation_m <= 1200:
        return ZONES[1]
    return ZONES[2]


def _exact_sen_slope(years: np.ndarray, values: np.ndarray) -> float:
    """Exact Theil–Sen slope: median of all pairwise annual slopes.

    This is the same estimator used by the shared Section 0 trend engine. No
    least-squares fit or OLS fallback is used.
    """
    x = np.asarray(years, dtype=float).ravel()
    y = np.asarray(values, dtype=float).ravel()
    if x.size != y.size:
        raise ValueError("Sen slope requires equal-length year and value arrays.")
    if x.size < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Sen slope requires at least two finite annual observations.")
    if np.any(np.diff(x) <= 0):
        raise ValueError("Sen slope requires strictly increasing, unique years.")
    i, j = np.triu_indices(y.size, k=1)
    slopes = (y[j] - y[i]) / (x[j] - x[i])
    if not np.isfinite(slopes).all():
        raise ValueError("Non-finite pairwise slopes encountered during Sen estimation.")
    return float(np.median(slopes))


def _sen_intercept(years: np.ndarray, values: np.ndarray, slope: float) -> float:
    """Median intercept used by the shared Section 0 Sen-line detrending."""
    x = np.asarray(years, dtype=float).ravel()
    y = np.asarray(values, dtype=float).ravel()
    return float(np.median(y - float(slope) * x))


def detrend_matrix(pivot: pd.DataFrame) -> pd.DataFrame:
    """Remove each location's robust Sen line from its annual time series.

    For every complete annual row, estimate the exact Sen slope as the median of
    all pairwise slopes and the intercept as median(y - slope*year), exactly
    matching the preprocessing used by the earlier Section 6 implementation via
    Section 0's analyze_trends(). The line is removed regardless of its p-values;
    this is residual preprocessing for spatial dcor, not a significance decision.

    No OLS least-squares fit or fallback is permitted. If the matrix contains a
    missing/non-finite value, fail explicitly rather than mixing detrending methods.
    """
    if pivot.empty:
        return pivot.copy()
    years = pd.to_numeric(pd.Index(pivot.columns), errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(years).all():
        raise ValueError("Annual pivot columns must all be numeric years.")
    if np.any(np.diff(years) <= 0):
        raise ValueError("Annual pivot columns must be strictly increasing and unique.")
    values = pivot.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Sen detrending expects a complete finite annual matrix.")

    residuals = np.empty_like(values, dtype=float)
    for row_index, row in enumerate(values):
        slope = _exact_sen_slope(years, row)
        intercept = _sen_intercept(years, row, slope)
        residuals[row_index] = row - (intercept + slope * years)
    return pd.DataFrame(residuals, index=pivot.index, columns=pivot.columns)


def null_threshold(n_years: int, percentile=NULL_PERCENTILE, draws=NULL_DRAWS, seed=NULL_RANDOM_SEED) -> float:
    """Percentile threshold of dcor between independent standard-normal series."""
    if n_years < 2:
        raise ValueError("At least two annual observations are required for a dcor null threshold.")
    rng = np.random.default_rng(seed)
    null_values = np.empty(int(draws), dtype=float)
    for i in range(int(draws)):
        x = rng.standard_normal(n_years)
        y = rng.standard_normal(n_years)
        null_values[i] = float(dcor.distance_correlation(x, y))
    return float(np.percentile(null_values, percentile))


def build_series_matrix(loc_df: pd.DataFrame, yearly_df: pd.DataFrame, var: str):
    """Build a complete 45-year location matrix and return its Sen-line residuals.

    Requiring all 45 annual values avoids comparing dcor pairs computed from
    different time spans or silently using a shorter location-specific record.
    """
    if var not in VARIABLES:
        raise ValueError(f"Unsupported annual variable: {var}")
    # Pivot aggregation handles accidental repeated location-year rows transparently;
    # duplicate rows are also counted and reported by the main audit.
    pivot = yearly_df.pivot_table(
        index="name_clean", columns="Year", values=var, aggfunc="mean"
    ).reindex(columns=EXPECTED_YEARS)
    pivot = pivot.dropna(axis=0, how="any")
    common_idx = pivot.index.intersection(loc_df.index)
    pivot = pivot.loc[common_idx].sort_index()
    merged = loc_df.loc[common_idx].copy().sort_index()
    if len(pivot) < 2:
        raise ValueError(
            f"Only {len(pivot)} locations have complete {START_YEAR}–{END_YEAR} "
            f"{var} series and valid coordinates/elevation; at least two are required."
        )
    return detrend_matrix(pivot), merged


def _sample_pairs(n_locations: int, max_pairs: int | None, seed: int):
    """Return deterministic (i,j) pair indices, sampling uniformly if necessary."""
    total_pairs = n_locations * (n_locations - 1) // 2
    if total_pairs == 0:
        return []
    if max_pairs is None or total_pairs <= max_pairs:
        return list(combinations(range(n_locations), 2))
    rng = np.random.default_rng(seed)
    # Generate a uniform sample without first materializing every possible pair.
    selected = set()
    while len(selected) < int(max_pairs):
        i = int(rng.integers(0, n_locations))
        j = int(rng.integers(0, n_locations - 1))
        if j >= i:
            j += 1
        a, b = (i, j) if i < j else (j, i)
        selected.add((a, b))
    return sorted(selected)


def pairwise_dcor_vs_distance(
    pivot: pd.DataFrame,
    merged: pd.DataFrame,
    max_pairs: int | None = None,
    seed: int = PAIR_RANDOM_SEED,
    n_jobs: int = N_JOBS,
) -> pd.DataFrame:
    """Calculate pairwise great-circle distances and biased distance correlations."""
    if len(pivot) != len(merged):
        raise ValueError("Pivot and location metadata must have the same ordered rows.")
    if not pivot.index.equals(merged.index):
        merged = merged.loc[pivot.index]
    pairs = _sample_pairs(len(pivot), max_pairs=max_pairs, seed=seed)
    if not pairs:
        return pd.DataFrame(columns=["distance_km", "dcor"])

    pair_array = np.asarray(pairs, dtype=int)
    lat = merged["lat"].to_numpy(dtype=float)
    lon = merged["long"].to_numpy(dtype=float)
    dists = haversine_km(
        lat[pair_array[:, 0]], lon[pair_array[:, 0]],
        lat[pair_array[:, 1]], lon[pair_array[:, 1]],
    )
    series = pivot.to_numpy(dtype=float)

    def _one(pair):
        i, j = int(pair[0]), int(pair[1])
        return float(dcor.distance_correlation(series[i], series[j]))

    dcors = Parallel(n_jobs=max(1, int(n_jobs)), prefer="threads", batch_size="auto")(
        delayed(_one)(pair) for pair in pair_array
    )
    out = pd.DataFrame({"distance_km": dists, "dcor": np.asarray(dcors, dtype=float)})
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["distance_km", "dcor"])
    return out


def correlogram(pair_df: pd.DataFrame, bins=DIST_BINS_KM) -> pd.DataFrame:
    """Aggregate pairwise dcor into the fixed 50-km bins from 0 to 2000 km."""
    if pair_df.empty:
        return pd.DataFrame(columns=["bin", "mean", "std", "count", "radius_km"])
    work = pair_df.copy()
    work["bin"] = pd.cut(work["distance_km"], bins=bins)
    agg = (
        work.dropna(subset=["bin"])
        .groupby("bin", observed=True)["dcor"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    agg["radius_km"] = agg["bin"].map(lambda interval: float(interval.mid)).astype(float)
    return agg


def find_critical_radius(agg: pd.DataFrame, threshold: float) -> float:
    """First 50-km bin midpoint where mean dcor falls below the null threshold."""
    if agg.empty:
        return float("nan")
    below = agg.loc[pd.to_numeric(agg["mean"], errors="coerce") < threshold]
    return float(below["radius_km"].iloc[0]) if not below.empty else float("nan")


def format_crit_label(r_crit: float) -> str:
    return f"critical radius = {r_crit:.0f} km" if np.isfinite(r_crit) else "no crossing within 2000 km"

# ==============================================================================
# 5. ANALYSIS AND OUTPUTS
# ==============================================================================
def _json_number(value):
    return None if not np.isfinite(value) else float(value)


def _save_correlogram(agg: pd.DataFrame, var: str, region: str) -> None:
    safe_region = (
        region.lower().replace(" ", "_").replace("<", "lt").replace(">", "gt")
        .replace("(", "").replace(")", "").replace("/", "_").replace("-", "_")
    )
    path = SPATIAL_OUT / f"dcor_bins_{var.lower()}_{safe_region}.csv"
    agg.drop(columns=["bin"], errors="ignore").to_csv(path, index=False)


def main() -> None:
    print("\n[Section 7] Computing Pan-India & topographic-zone spatial radii using dcor...")
    loc_df, yearly_df = load_dcor_annual_data()

    # Audit repeated location-year records before pivot_table averages them.
    duplicate_rows = int(yearly_df.duplicated(subset=["name_clean", "Year"], keep=False).sum())
    if duplicate_rows:
        print(
            f"[Input audit] {duplicate_rows} rows belong to duplicated location-year keys; "
            "pivot_table will average duplicate annual values."
        )

    n_years = int(len(EXPECTED_YEARS))
    threshold = null_threshold(n_years)
    print(
        f"[Null calibration] {NULL_PERCENTILE}th percentile of {NULL_DRAWS:,} "
        f"independent {n_years}-year series: dcor = {threshold:.4f}"
    )

    # Collect per-variable results so the figure can preserve the supplied 1x2 layout.
    radius_records: dict[str, float] = {}
    overall_json: dict[str, float | None] = {}
    zone_json: dict[str, float | None] = {}
    detail_rows = []

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), sharey=True)

    for ax, var in zip(axes, VARIABLES):
        print(f"\n[{var}] Building complete annual matrix...")
        pivot, merged = build_series_matrix(loc_df, yearly_df, var)
        merged = merged.copy()
        merged["zone"] = merged["elevation_m"].apply(zone_of)
        n_all = len(pivot)
        print(f"[{var}] Complete 45-year locations: {n_all:,}")

        # 1. All India
        pair_all = pairwise_dcor_vs_distance(
            pivot, merged, max_pairs=MAX_PAIRS_OVERALL, seed=PAIR_RANDOM_SEED, n_jobs=N_JOBS,
        )
        agg_all = correlogram(pair_all)
        r_all = find_critical_radius(agg_all, threshold)
        radius_records[f"{var} | All India"] = r_all
        overall_json[var] = _json_number(r_all)
        _save_correlogram(agg_all, var, "all_india")
        detail_rows.append({
            "variable": var, "region": "All India", "n_locations": n_all,
            "n_pairs_used": int(len(pair_all)), "critical_radius_km": _json_number(r_all),
            "null_threshold_dcor": threshold,
        })

        ax.plot(
            agg_all["radius_km"], agg_all["mean"], color=ALL_INDIA_COLOR, lw=2.5,
            label=f"All India ({n_all} locs): {format_crit_label(r_all)}", zorder=3,
        )

        # 2. Topographic zones
        for zone_index, zone in enumerate(ZONES):
            names_zone = merged.index[merged["zone"].eq(zone)]
            sub_pivot = pivot.loc[names_zone]
            sub_merged = merged.loc[names_zone]
            n_zone = len(sub_pivot)
            if n_zone < MIN_LOCATIONS_PER_ZONE:
                r_zone = float("nan")
                zone_json[f"{var}__{zone}"] = None
                radius_records[f"{var} | {zone}"] = r_zone
                print(f"[{var} | {zone}] Skipped: only {n_zone} locations (<{MIN_LOCATIONS_PER_ZONE}).")
                detail_rows.append({
                    "variable": var, "region": zone, "n_locations": n_zone,
                    "n_pairs_used": 0, "critical_radius_km": None,
                    "null_threshold_dcor": threshold,
                    "status": f"too_few_locations_lt_{MIN_LOCATIONS_PER_ZONE}",
                })
                continue

            pair_zone = pairwise_dcor_vs_distance(
                sub_pivot, sub_merged, max_pairs=MAX_PAIRS_PER_ZONE,
                seed=PAIR_RANDOM_SEED + zone_index + 1, n_jobs=N_JOBS,
            )
            agg_zone = correlogram(pair_zone)
            r_zone = find_critical_radius(agg_zone, threshold)
            radius_records[f"{var} | {zone}"] = r_zone
            zone_json[f"{var}__{zone}"] = _json_number(r_zone)
            _save_correlogram(agg_zone, var, zone)
            detail_rows.append({
                "variable": var, "region": zone, "n_locations": n_zone,
                "n_pairs_used": int(len(pair_zone)), "critical_radius_km": _json_number(r_zone),
                "null_threshold_dcor": threshold,
            })

            ax.plot(
                agg_zone["radius_km"], agg_zone["mean"], color=ZONE_COLORS[zone],
                lw=1.35, label=f"{zone} ({n_zone} locs): {format_crit_label(r_zone)}", zorder=4,
            )

        ax.axhline(
            threshold, color="black", ls="--", lw=1.0,
            label=f"independence level (dcor = {threshold:.2f})",
        )
        if np.isfinite(r_all):
            ax.axvline(r_all, color="dimgray", ls=":", lw=1.5)
        ax.set_title(var, fontsize=13, fontweight="bold")
        ax.set_xlabel("Distance between locations (km)", fontsize=11)
        ax.set_xlim(0, 2050)
        ax.grid(True, linestyle="--", alpha=0.2)
        ax.legend(fontsize=8.3, loc="upper right", frameon=True)

    axes[0].set_ylabel("Mean distance correlation (dcor), Sen-line detrended", fontsize=11)
    fig.suptitle(
        f"Spatial radius of interpolation: distance correlation vs distance ({START_YEAR}–{END_YEAR})",
        fontsize=15, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    figure_path = SPATIAL_OUT / "fig5_spatial_radius_dcor.png"
    fig.savefig(figure_path, dpi=250, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

    # Compact summary retaining the requested variable/region names.
    radius_series = pd.Series(radius_records, dtype=float, name="critical_radius_km")
    print("\n" + "=" * 68)
    print("SPATIAL RADIUS OF INTERPOLATION (km)")
    print("=" * 68)
    print(radius_series.to_string())

    summary_csv = SPATIAL_OUT / "critical_radius_summary.csv"
    radius_series.to_csv(summary_csv, header=True)

    details_csv = SPATIAL_OUT / "critical_radius_diagnostics.csv"
    pd.DataFrame(detail_rows).to_csv(details_csv, index=False)

    json_path = SPATIAL_OUT / "critical_radius_km.json"
    payload = {
        "study_period": {"start_year": START_YEAR, "end_year": END_YEAR, "n_years": n_years},
        "annual_input_builder": {
            "source_directory": str(DATA_DIR),
            "annual_master_csv": str(YEARLY_CSV),
            "daily_aggregation": "daily mean temperature; daily summed precipitation",
            "annual_aggregation": "annual mean of daily mean temperature; annual sum of daily precipitation totals",
            "minimum_valid_day_coverage_per_metric": MIN_ANNUAL_DAY_COVERAGE,
            "timestamps": "source timestamps treated as already IST; no timezone conversion",
        },
        "overall_km": overall_json,
        "by_zone_km": zone_json,
        "summary_table_km": {key: _json_number(value) for key, value in radius_records.items()},
        "threshold_used": round(threshold, 6),
        "threshold_basis": (
            f"{NULL_PERCENTILE}th percentile of dcor between {NULL_DRAWS} "
            f"independent Gaussian {n_years}-year series"
        ),
        "detrending": (
            "location-specific exact Sen/Theil linear detrending; slope is the median "
            "of all pairwise annual slopes and intercept is median(y - slope*year); "
            "applied to every complete location series regardless of trend significance"
        ),
        "distance_bins_km": [float(DIST_BINS_KM[0]), float(DIST_BINS_KM[-1])],
        "bin_width_km": 50,
        "pair_sampling": {
            "all_india_max_pairs": MAX_PAIRS_OVERALL,
            "per_zone_max_pairs": MAX_PAIRS_PER_ZONE,
            "random_seed": PAIR_RANDOM_SEED,
        },
    }
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)

    print(f"\nSaved figure       : {figure_path}")
    print(f"Saved summary CSV : {summary_csv}")
    print(f"Saved diagnostics : {details_csv}")
    print(f"Saved JSON        : {json_path}")
    print(f"Saved binned data : {SPATIAL_OUT}/dcor_bins_*.csv")


if __name__ == "__main__":
    main()