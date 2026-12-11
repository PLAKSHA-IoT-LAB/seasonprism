#!/usr/bin/env python3
"""MODULE 1 — PAN-INDIA FEATURE-SPACE RANKING
Purpose: identify measurement-variable combinations that best support climatological K-means partitioning and describe pairwise variable association.
Inputs: location metadata and per-location hourly ERA5 CSVs.
Outputs: ranked feature-space summary CSV and pairwise Spearman/distance-correlation summary CSV.
Method: deterministic spatially balanced maximin location sampling; 365-DOY daily climatologies; circular interpolation and smoothing; all eligible variable combinations; K=2–8; reject solutions below this module's 4-observation minimum; equal-weight mean of normalized Silhouette, Calinski–Harabasz and inverse Davies–Bouldin scores.
Execution/dependency: independent raw-data branch; no downstream numbered module requires its files in the supplied pipeline.

SOURCE MODULE DESCRIPTION
-------------------------
Pan-India spatially balanced feature-space ranking from hourly location CSVs.

The script writes TWO summary CSVs:
1. Ranked feature-space table, averaged across the sampled locations.
2. Pairwise Spearman and distance-correlation (dCor) summary across those same
   locations and 365-DOY climatological profiles.

No per-location profiles, diagnostics, status files, or plots are written.

Method
------
1. Read location metadata (name, latitude, longitude) and scan source CSV headers
   / a small data sample to discover numeric, non-timestamp measurement columns.
2. Retain columns shared by all readable location files, excluding timestamps and
   obvious ID/geographic metadata. Every other common numeric measurement column
   is eligible; variable names are not hard-coded.
3. Order candidate locations using deterministic greedy maximin sampling in
   equal-area EPSG:6933. Load profiles in that order until N (default 300) pass QC.
4. For each accepted location, construct one 365-day climatological profile from
   1981-2025 (configurable): daily mean for ordinary variables, daily sum for
   precipitation/rain variables, then average by literal day-of-year. Retain Feb
   29 at DOY 60 and exclude only DOY 366. Require >=300 complete DOYs, then use
   circular interpolation and 7-day circular smoothing.
5. Generate every combination of common variables from pairs to all variables.
   Standardize each feature space and fit KMeans for K=2..8 (configurable).
6. Reject K solutions with a cluster smaller than 4 DOY observations. Calculate
   Silhouette, Calinski-Harabasz, and Davies-Bouldin.
7. Within each location, min-max scale Silhouette and CH (higher is better),
   min-max scale and invert DB (lower is better), all to [0,1]. If a metric is
   constant within a location, assign its eligible trials the neutral score 0.5.
   Average the three normalized scores equally. Average over eligible K within
   each location-space, then take the arithmetic mean across sampled locations.
8. On the same accepted locations and their same 365-DOY profiles, calculate
   pairwise Spearman rho and biased sample distance correlation for every
   unordered pair of common measurement variables. Report national mean/median
   and interquartile summaries; these are descriptive associations across DOYs,
   not inferential p-value tests.

Example
-------
python3 panindia_feature_space_ranker.py \
  --data-dir /home/administrator/pg_era5_workspace/extracted_csvs \
  --locations /home/administrator/pg_era5_workspace/sampled_1000_locations.csv \
  --output /home/administrator/pg_era5_workspace/new_run/module_1_feature_ranking/panindia_feature_spaces_ranked.csv \
  --sample-size 300 --workers auto
"""

from __future__ import annotations

import argparse
import itertools
import os
import re
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# ------------------------------ Defaults -----------------------------------
DEFAULT_WORKSPACE = os.environ.get("CLIMATOLOGY_WORKSPACE", "/home/administrator/pg_era5_workspace")
DEFAULT_DATA_DIR = os.path.join(DEFAULT_WORKSPACE, "extracted_csvs")
DEFAULT_LOCATIONS = os.path.join(DEFAULT_WORKSPACE, "sampled_1000_locations.csv")
DEFAULT_OUTPUT = os.path.join(
    DEFAULT_WORKSPACE, "new_run", "module_1_feature_ranking", "panindia_feature_spaces_ranked.csv"
)

START_YEAR_DEFAULT = 1981
END_YEAR_DEFAULT = 2025
SAMPLE_SIZE_DEFAULT = 300
SAMPLE_SEED_DEFAULT = 42026
MIN_VALID_DOYS = 300
K_VALUES_DEFAULT = tuple(range(2, 9))
MIN_CLUSTER_SIZE = 4
KMEANS_SEED = 42
KMEANS_N_INIT = 10
KMEANS_MAX_ITER = 300
PROFILE_SMOOTH_DAYS = 7
HEADER_PROBE_ROWS = 100

TIME_ALIASES = {
    "time", "timestamp", "timestamp_ist", "datetime", "datetime_ist",
    "date", "date_time", "valid_time", "observation_time",
}
# These are metadata rather than measured climate variables. Other numeric
# non-timestamp columns are discovered from the actual CSVs and included.
METADATA_ALIASES = {
    "name", "location", "location_name", "id", "station_id", "location_id",
    "latitude", "longitude", "lat", "long", "lon", "elevation", "elevation_m",
    "altitude", "year", "month", "day", "hour", "doy", "day_of_year",
}


def log(message: str) -> None:
    print(message, flush=True)


def norm_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def safe_name(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value).strip()).strip("_") or "variable"


def find_timestamp_column(columns) -> str | None:
    lookup = {norm_key(c): str(c) for c in columns}
    for alias in TIME_ALIASES:
        key = norm_key(alias)
        if key in lookup:
            return lookup[key]
    return None


def read_csv_with_header_detection(path: str, nrows: int | None = None) -> pd.DataFrame:
    """Read ordinary CSVs; if timestamp is absent, retry after a metadata preamble."""
    first_error = None
    try:
        frame = pd.read_csv(path, nrows=nrows, low_memory=False)
        if find_timestamp_column(frame.columns) is not None:
            return frame
    except Exception as exc:
        first_error = exc

    header_line = None
    with open(path, "r", encoding="utf-8-sig", errors="replace") as stream:
        for i, line in enumerate(stream):
            low = line.lower()
            if any(token in low for token in ("timestamp_ist", "time,", "datetime")):
                header_line = i
                break
    if header_line is None:
        if first_error is not None:
            raise first_error
        raise ValueError("Could not locate CSV header row with a recognised timestamp")
    frame = pd.read_csv(path, skiprows=header_line, nrows=nrows, low_memory=False)
    if find_timestamp_column(frame.columns) is None:
        raise ValueError("Timestamp not recognised after locating the preamble/header")
    return frame


def inspect_source(path: str, name: str) -> dict:
    """Probe numeric columns and retain the original header for each canonical key."""
    try:
        probe = read_csv_with_header_detection(path, nrows=HEADER_PROBE_ROWS)
        time_col = find_timestamp_column(probe.columns)
        if time_col is None:
            raise ValueError("timestamp column not recognised")
        numeric = {}
        for col in probe.columns:
            key = norm_key(col)
            if col == time_col or key in {norm_key(x) for x in TIME_ALIASES}:
                continue
            if key in {norm_key(x) for x in METADATA_ALIASES} or key.startswith("unnamed"):
                continue
            values = pd.to_numeric(probe[col], errors="coerce")
            if int(values.notna().sum()) >= min(3, len(probe)):
                numeric[key] = str(col)
        if not numeric:
            raise ValueError("no numeric non-timestamp measurement columns detected")
        return {
            "name": str(name), "path": path, "time_col": str(time_col),
            "numeric_columns": numeric, "status": "ok", "error": "",
        }
    except Exception as exc:
        return {
            "name": str(name), "path": path, "time_col": None,
            "numeric_columns": {}, "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }


def resolve_metadata_columns(df: pd.DataFrame) -> tuple[str, str, str]:
    name_col = next((c for c in ("name", "location", "location_name") if c in df.columns), None)
    lat_col = next((c for c in ("lat", "latitude") if c in df.columns), None)
    lon_col = next((c for c in ("long", "lon", "longitude") if c in df.columns), None)
    if name_col is None or lat_col is None or lon_col is None:
        raise KeyError("Location metadata requires name, latitude and longitude columns")
    return name_col, lat_col, lon_col


def spatial_maximin_order(metadata: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Deterministic greedy maximin order in equal-area EPSG:6933."""
    from pyproj import Transformer

    coords = metadata[["long", "lat"]].to_numpy(dtype=float)
    if not np.isfinite(coords).all():
        raise ValueError("Non-finite coordinates reached spatial sampler")
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)
    x, y = transformer.transform(coords[:, 0], coords[:, 1])
    xy = np.column_stack((x, y)).astype(float)
    rng = np.random.default_rng(seed)
    first = int(rng.integers(0, len(xy)))
    order = [first]
    min_dist2 = np.sum((xy - xy[first]) ** 2, axis=1)
    min_dist2[first] = -1.0
    for _ in range(1, len(xy)):
        nxt = int(np.argmax(min_dist2))
        order.append(nxt)
        dist2 = np.sum((xy - xy[nxt]) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, dist2)
        min_dist2[order] = -1.0
    result = metadata.iloc[order].copy().reset_index(drop=True)
    result["spatial_order"] = np.arange(1, len(result) + 1)
    return result


def parse_times(values: pd.Series) -> pd.Series:
    """Parse as supplied; timestamps in this project are already IST."""
    if pd.api.types.is_numeric_dtype(values):
        return pd.to_datetime(values, unit="s", errors="coerce")
    return pd.to_datetime(values, errors="coerce")


def is_accumulation_variable(column_name: str) -> bool:
    key = norm_key(column_name)
    return any(token in key for token in ("precip", "rainfall", "rain"))


def circular_interpolate(values: np.ndarray) -> np.ndarray:
    """Interpolate missing entries on a circular 365-day axis."""
    arr = np.asarray(values, dtype=float)
    x = np.arange(arr.size, dtype=float)
    valid = np.isfinite(arr)
    if valid.sum() == 0:
        raise ValueError("A variable has no valid climatological DOYs")
    xv = x[valid]
    yv = arr[valid]
    xp = np.concatenate((xv - arr.size, xv, xv + arr.size))
    yp = np.tile(yv, 3)
    return np.interp(x, xp, yp)


def circular_smooth(values: np.ndarray, window: int = PROFILE_SMOOTH_DAYS) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    width = max(1, int(window))
    if width % 2 == 0:
        width += 1
    if width == 1:
        return arr.copy()
    half = width // 2
    extended = np.concatenate((arr[-half:], arr, arr[:half]))
    return (
        pd.Series(extended)
        .rolling(width, center=True, min_periods=width)
        .mean()
        .to_numpy()[half:half + len(arr)]
    )


def load_location_profile(
    candidate: dict,
    common_keys: list[str],
    start_year: int,
    end_year: int,
    min_valid_doys: int,
) -> dict:
    """Load one location and create the common 365-DOY profile for all variables."""
    try:
        # Each file may differ in column capitalization; use its own inspected header map.
        path = candidate["path"]
        meta = candidate["inspection"]
        key_to_original = meta["numeric_columns"]
        missing_keys = [key for key in common_keys if key not in key_to_original]
        if missing_keys:
            raise ValueError(f"Common columns missing: {missing_keys}")
        time_col = meta["time_col"]
        usecols = [time_col] + [key_to_original[k] for k in common_keys]
        raw = pd.read_csv(path, usecols=usecols, low_memory=False)
        raw = raw.rename(columns={time_col: "__time__"})
        raw["__time__"] = parse_times(raw["__time__"])
        raw = raw.dropna(subset=["__time__"])
        raw = raw.loc[raw["__time__"].dt.year.between(start_year, end_year)].copy()
        if raw.empty:
            raise ValueError(f"No timestamped observations in {start_year}-{end_year}")

        # Map normalized column names to stable output feature labels from the first file.
        output_names = candidate["common_display_names"]
        daily_columns: dict[str, pd.Series] = {}
        indexed = raw.set_index("__time__").sort_index()
        for key in common_keys:
            original = key_to_original[key]
            values = pd.to_numeric(indexed[original], errors="coerce")
            if is_accumulation_variable(original):
                daily = values.resample("D").sum(min_count=1)
            else:
                daily = values.resample("D").mean()
            daily_columns[output_names[key]] = daily

        daily_frame = pd.DataFrame(daily_columns)
        daily_frame.index.name = "date"
        doy = daily_frame.index.dayofyear
        daily_frame = daily_frame.loc[np.asarray(doy) <= 365].copy()  # exclude only DOY 366
        daily_frame["__doy365__"] = daily_frame.index.dayofyear
        profile = daily_frame.groupby("__doy365__")[list(output_names.values())].mean()
        profile = profile.reindex(range(1, 366))

        complete_rows = profile.notna().all(axis=1)
        n_valid = int(complete_rows.sum())
        if n_valid < min_valid_doys:
            raise ValueError(
                f"Only {n_valid}/365 complete climatological DOYs; minimum={min_valid_doys}"
            )

        for column in profile.columns:
            profile[column] = circular_interpolate(profile[column].to_numpy(dtype=float))
        matrix = profile.to_numpy(dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite values remain after circular interpolation")
        profile.index = pd.Index(range(1, 366), name="DOY365")
        return {
            "name": candidate["name"], "ok": True, "profile": profile,
            "valid_doys": n_valid, "n_daily_records": len(daily_frame), "error": "",
        }
    except Exception as exc:
        return {
            "name": candidate["name"], "ok": False, "profile": None,
            "valid_doys": 0, "n_daily_records": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def metric_minmax(values: pd.Series, higher_is_better: bool) -> pd.Series:
    x = pd.to_numeric(values, errors="coerce").astype(float)
    result = pd.Series(np.nan, index=x.index, dtype=float)
    valid = x.notna() & np.isfinite(x)
    if not valid.any():
        return result
    low = float(x.loc[valid].min())
    high = float(x.loc[valid].max())
    if np.isclose(low, high):
        result.loc[valid] = 0.5
    else:
        scaled = (x.loc[valid] - low) / (high - low)
        result.loc[valid] = scaled if higher_is_better else 1.0 - scaled
    return result


def build_feature_spaces(variable_names: list[str], min_size: int = 2) -> list[tuple[str, tuple[str, ...]]]:
    return [
        (" + ".join(combo), tuple(combo))
        for size in range(min_size, len(variable_names) + 1)
        for combo in itertools.combinations(variable_names, size)
    ]


def score_one_location(
    name: str,
    profile: pd.DataFrame,
    feature_spaces: list[tuple[str, tuple[str, ...]]],
    k_values: tuple[int, ...],
    min_cluster_size: int,
) -> pd.DataFrame:
    rows: list[dict] = []
    for space_name, variables in feature_spaces:
        raw = profile[list(variables)].to_numpy(dtype=float)
        smoothed = np.column_stack([circular_smooth(raw[:, j]) for j in range(raw.shape[1])])
        if not np.isfinite(smoothed).all():
            continue
        X = StandardScaler().fit_transform(smoothed)
        # Constant dimensions contribute zero after StandardScaler; if the entire
        # matrix is constant, KMeans cannot define meaningful clusters.
        if np.all(np.nanstd(X, axis=0) < 1e-12):
            continue
        distances = cdist(X, X, metric="euclidean")
        for k in k_values:
            row = {
                "location": name,
                "feature_space": space_name,
                "n_variables": len(variables),
                "k": int(k),
                "silhouette": np.nan,
                "calinski_harabasz": np.nan,
                "davies_bouldin": np.nan,
                "smallest_cluster_n": np.nan,
                "eligible": False,
            }
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = KMeans(
                        n_clusters=int(k), random_state=KMEANS_SEED,
                        n_init=KMEANS_N_INIT, max_iter=KMEANS_MAX_ITER,
                        algorithm="lloyd",
                    )
                    labels = model.fit_predict(X)
                counts = np.bincount(labels, minlength=int(k))
                smallest = int(counts.min())
                row["smallest_cluster_n"] = smallest
                if len(np.unique(labels)) != int(k) or smallest < min_cluster_size:
                    rows.append(row)
                    continue
                row["silhouette"] = float(
                    silhouette_score(distances, labels, metric="precomputed")
                )
                row["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
                row["davies_bouldin"] = float(davies_bouldin_score(X, labels))
                row["eligible"] = True
            except Exception:
                # An isolated location/space/K failure must not stop the full audit.
                pass
            rows.append(row)
        del distances

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    eligible = result["eligible"] & result[[
        "silhouette", "calinski_harabasz", "davies_bouldin"
    ]].apply(lambda col: np.isfinite(pd.to_numeric(col, errors="coerce"))).all(axis=1)
    valid_index = result.index[eligible]
    result["silhouette_minmax"] = np.nan
    result["ch_minmax"] = np.nan
    result["db_inverse_minmax"] = np.nan
    result["composite_score"] = np.nan
    if len(valid_index):
        result.loc[valid_index, "silhouette_minmax"] = metric_minmax(
            result.loc[valid_index, "silhouette"], True
        )
        result.loc[valid_index, "ch_minmax"] = metric_minmax(
            result.loc[valid_index, "calinski_harabasz"], True
        )
        result.loc[valid_index, "db_inverse_minmax"] = metric_minmax(
            result.loc[valid_index, "davies_bouldin"], False
        )
        result.loc[valid_index, "composite_score"] = result.loc[
            valid_index, ["silhouette_minmax", "ch_minmax", "db_inverse_minmax"]
        ].mean(axis=1)
    return result



def centered_euclidean_distance(values: np.ndarray) -> np.ndarray:
    """Return the doubly-centred pairwise Euclidean distance matrix for one vector."""
    x = np.asarray(values, dtype=float).reshape(-1)
    if x.size < 3 or not np.isfinite(x).all():
        raise ValueError("Distance correlation requires >=3 finite paired observations")
    distance = np.abs(x[:, None] - x[None, :])
    row_mean = distance.mean(axis=1, keepdims=True)
    col_mean = distance.mean(axis=0, keepdims=True)
    grand_mean = float(distance.mean())
    return distance - row_mean - col_mean + grand_mean


def distance_correlation_from_centered(a_centered: np.ndarray,
                                        b_centered: np.ndarray) -> float:
    """Biased/sample distance correlation, using double-centred distance matrices.

    This is the standard non-negative biased sample estimator. It is descriptive;
    no p-value is calculated because the 365 DOYs form a climatological profile,
    not 365 independent spatial replicates.
    """
    dcov2 = float(np.mean(a_centered * b_centered))
    dvar_x2 = float(np.mean(a_centered * a_centered))
    dvar_y2 = float(np.mean(b_centered * b_centered))
    denom = float(np.sqrt(dvar_x2 * dvar_y2))
    if not np.isfinite(denom) or denom <= np.finfo(float).eps:
        return np.nan
    # The biased estimator is theoretically non-negative; clamp tiny floating
    # point negatives to zero before taking the square root.
    squared_dcor = max(0.0, dcov2) / denom
    return float(np.sqrt(min(1.0, squared_dcor)))


def pairwise_dependence_one_location(
    name: str,
    profile: pd.DataFrame,
    variable_names: list[str],
) -> pd.DataFrame:
    """Calculate pairwise Spearman and dCor across the 365 smoothed DOY values.

    Profiles are smoothed with the same seven-day circular window used by the
    clustering scorer. Correlations are calculated separately for each location;
    national summaries subsequently give each location equal weight.
    """
    if len(variable_names) < 2:
        return pd.DataFrame(columns=[
            "location", "variable_1", "variable_2", "spearman_rho", "distance_correlation"
        ])

    values = np.column_stack([
        circular_smooth(profile[column].to_numpy(dtype=float))
        for column in variable_names
    ])
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite smoothed profile values for {name}")

    # Precompute each variable's centred distance matrix once per location.
    # The correlation pool is capped in main() to limit memory use.
    centered_distances = {
        variable: centered_euclidean_distance(values[:, index])
        for index, variable in enumerate(variable_names)
    }

    rows = []
    for i, variable_1 in enumerate(variable_names[:-1]):
        x = values[:, i]
        for j in range(i + 1, len(variable_names)):
            variable_2 = variable_names[j]
            y = values[:, j]

            if np.std(x) <= np.finfo(float).eps or np.std(y) <= np.finfo(float).eps:
                rho = np.nan
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rho = float(spearmanr(x, y).statistic)

            dcor = distance_correlation_from_centered(
                centered_distances[variable_1], centered_distances[variable_2]
            )
            rows.append({
                "location": name,
                "variable_1": variable_1,
                "variable_2": variable_2,
                "spearman_rho": rho,
                "distance_correlation": dcor,
            })

    return pd.DataFrame(rows)


def aggregate_pairwise_dependence(
    location_pair_results: list[pd.DataFrame],
    sample_size_requested: int,
) -> pd.DataFrame:
    """Summarise per-location pairwise associations with equal location weighting."""
    usable = [frame for frame in location_pair_results if frame is not None and not frame.empty]
    if not usable:
        raise RuntimeError("No pairwise dependence results were produced")

    data = pd.concat(usable, ignore_index=True)
    summary = data.groupby(["variable_1", "variable_2"], as_index=False).agg(
        mean_spearman_rho=("spearman_rho", "mean"),
        median_spearman_rho=("spearman_rho", "median"),
        spearman_q25=("spearman_rho", lambda x: x.quantile(0.25)),
        spearman_q75=("spearman_rho", lambda x: x.quantile(0.75)),
        mean_absolute_spearman=("spearman_rho", lambda x: x.abs().mean()),
        median_distance_correlation=("distance_correlation", "median"),
        mean_distance_correlation=("distance_correlation", "mean"),
        dcor_q25=("distance_correlation", lambda x: x.quantile(0.25)),
        dcor_q75=("distance_correlation", lambda x: x.quantile(0.75)),
        n_locations_spearman=("spearman_rho", "count"),
        n_locations_dcor=("distance_correlation", "count"),
    )
    summary["sample_size_requested"] = int(sample_size_requested)
    summary["profile_basis"] = "365-day climatological profile; smoothed with 7-day circular window"
    summary["interpretation"] = (
        "Descriptive dependence across DOYs, calculated per location then summarised nationally"
    )
    return summary.sort_values(
        ["variable_1", "variable_2"], ascending=[True, True]
    ).reset_index(drop=True)


def aggregate_rank_table(location_results: list[pd.DataFrame], sample_size: int) -> pd.DataFrame:
    usable = [frame for frame in location_results if frame is not None and not frame.empty]
    if not usable:
        raise RuntimeError("No location produced any feature-space/K score")
    diagnostics = pd.concat(usable, ignore_index=True)
    diagnostics = diagnostics.loc[diagnostics["composite_score"].notna()].copy()
    if diagnostics.empty:
        raise RuntimeError("No eligible K solutions survived the cluster-size guard")

    # First average across eligible K within each location-feature-space. This gives
    # every location equal weight in the final all-location average.
    by_location = diagnostics.groupby(["location", "feature_space", "n_variables"], as_index=False).agg(
        location_composite_score=("composite_score", "mean"),
        location_silhouette_minmax=("silhouette_minmax", "mean"),
        location_ch_minmax=("ch_minmax", "mean"),
        location_db_inverse_minmax=("db_inverse_minmax", "mean"),
        location_silhouette=("silhouette", "mean"),
        location_ch=("calinski_harabasz", "mean"),
        location_db=("davies_bouldin", "mean"),
        eligible_k_count=("k", "nunique"),
    )

    ranked = by_location.groupby(["feature_space", "n_variables"], as_index=False).agg(
        mean_composite_score=("location_composite_score", "mean"),
        mean_silhouette_minmax=("location_silhouette_minmax", "mean"),
        mean_ch_minmax=("location_ch_minmax", "mean"),
        mean_db_inverse_minmax=("location_db_inverse_minmax", "mean"),
        mean_silhouette=("location_silhouette", "mean"),
        mean_calinski_harabasz=("location_ch", "mean"),
        mean_davies_bouldin=("location_db", "mean"),
        mean_eligible_k_count=("eligible_k_count", "mean"),
        n_locations_scored=("location", "nunique"),
    )
    ranked["sample_size_requested"] = int(sample_size)
    ranked["location_coverage_pct"] = 100.0 * ranked["n_locations_scored"] / sample_size
    ranked = ranked.sort_values(
        ["mean_composite_score", "feature_space"],
        ascending=[False, True],
    ).reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    return ranked


def parse_k_values(text: str) -> tuple[int, ...]:
    try:
        values = tuple(sorted({int(part.strip()) for part in text.split(",") if part.strip()}))
    except Exception as exc:
        raise argparse.ArgumentTypeError(f"Invalid K list: {text}") from exc
    if len(values) < 2 or values[0] < 2:
        raise argparse.ArgumentTypeError("Specify at least two K values, all >=2")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--locations", default=DEFAULT_LOCATIONS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help="Ranked feature-space summary CSV")
    parser.add_argument(
        "--correlation-output", default=None,
        help="Pairwise Spearman/dCor summary CSV (default: alongside --output)"
    )
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE_DEFAULT)
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED_DEFAULT)
    parser.add_argument("--workers", default="auto", help="'auto' or a positive integer")
    parser.add_argument("--max-auto-workers", type=int, default=32)
    parser.add_argument("--start-year", type=int, default=START_YEAR_DEFAULT)
    parser.add_argument("--end-year", type=int, default=END_YEAR_DEFAULT)
    parser.add_argument("--k-values", type=parse_k_values, default=K_VALUES_DEFAULT)
    parser.add_argument("--min-valid-doys", type=int, default=MIN_VALID_DOYS)
    parser.add_argument("--min-cluster-size", type=int, default=MIN_CLUSTER_SIZE)
    parser.add_argument("--header-progress-every", type=int, default=100)
    args = parser.parse_args()

    if args.sample_size < 2:
        parser.error("--sample-size must be >= 2")
    if args.start_year > args.end_year:
        parser.error("--start-year cannot exceed --end-year")
    if not os.path.isdir(args.data_dir):
        raise FileNotFoundError(f"Input data directory not found: {args.data_dir}")
    if not os.path.isfile(args.locations):
        raise FileNotFoundError(f"Location metadata file not found: {args.locations}")

    cpu_count = os.cpu_count() or 1
    if str(args.workers).lower() == "auto":
        workers = max(1, min(cpu_count, max(1, args.max_auto_workers)))
    else:
        workers = int(args.workers)
        if workers < 1:
            parser.error("--workers must be 'auto' or a positive integer")

    started = time.perf_counter()
    log("=" * 92)
    log("PAN-INDIA SPATIALLY BALANCED FEATURE-SPACE RANKING")
    log(f"Input directory : {os.path.abspath(args.data_dir)}")
    log(f"Metadata file   : {os.path.abspath(args.locations)}")
    log(f"Output file     : {os.path.abspath(args.output)}")
    log(f"CPU cores       : {cpu_count} | concurrent workers: {workers}")
    log(f"Sample target   : {args.sample_size} | period: {args.start_year}-{args.end_year}")
    log(f"K values        : {list(args.k_values)} | minimum cluster size: {args.min_cluster_size}")
    log("=" * 92)

    # Load and normalize spatial metadata.
    locs = pd.read_csv(args.locations)
    name_col, lat_col, lon_col = resolve_metadata_columns(locs)
    locs = locs.rename(columns={name_col: "name", lat_col: "lat", lon_col: "long"})
    locs["name"] = locs["name"].astype(str)
    locs["lat"] = pd.to_numeric(locs["lat"], errors="coerce")
    locs["long"] = pd.to_numeric(locs["long"], errors="coerce")
    locs = locs.drop_duplicates("name")
    locs = locs.loc[np.isfinite(locs["lat"]) & np.isfinite(locs["long"])].copy()
    log(f"[1/6] Spatial metadata: {len(locs):,} unique locations with valid coordinates")
    if len(locs) < args.sample_size:
        raise RuntimeError(f"Only {len(locs)} locations with coordinates; requested {args.sample_size}")

    # Scan files listed in metadata; inspect numeric non-timestamp columns.
    log("[2/6] Scanning CSV headers and probing numeric measurement columns...")
    names = locs["name"].tolist()
    inspections: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(inspect_source, os.path.join(args.data_dir, f"{name}.csv"), name): name
            for name in names
        }
        done = 0
        for future in as_completed(futures):
            record = future.result()
            inspections[record["name"]] = record
            done += 1
            if done % max(1, args.header_progress_every) == 0 or done == len(names):
                readable = sum(x["status"] == "ok" for x in inspections.values())
                log(f"  inspected {done:,}/{len(names):,}; readable={readable:,}; elapsed={time.perf_counter()-started:.1f}s")

    readable_names = [name for name in names if inspections[name]["status"] == "ok"]
    if len(readable_names) < args.sample_size:
        raise RuntimeError(
            f"Only {len(readable_names)} readable location CSVs; requested sample={args.sample_size}"
        )

    # Common numeric measurement columns ensure feature spaces are compared using
    # the same variables at every sampled location.
    common_keys = set(inspections[readable_names[0]]["numeric_columns"])
    for name in readable_names[1:]:
        common_keys.intersection_update(inspections[name]["numeric_columns"])
    common_keys = sorted(common_keys)
    if len(common_keys) < 2:
        raise RuntimeError(
            f"Only {len(common_keys)} common numeric non-timestamp columns found: {common_keys}"
        )
    first_map = inspections[readable_names[0]]["numeric_columns"]
    display_names = {key: first_map[key] for key in common_keys}
    log(f"  common numeric measurement columns ({len(common_keys)}): {list(display_names.values())}")
    log("  numeric columns not shared by every readable CSV are excluded for fair comparison")

    # Build candidate records with only files having every common variable.
    candidate_frame = locs.loc[locs["name"].isin(readable_names)].copy()
    spatial_order = spatial_maximin_order(candidate_frame, args.seed)
    candidates = []
    for row in spatial_order.to_dict("records"):
        name = row["name"]
        item = dict(row)
        item["path"] = inspections[name]["path"]
        item["inspection"] = inspections[name]
        item["common_display_names"] = display_names
        candidates.append(item)
    log(f"[3/6] Greedy maximin EPSG:6933 ordering created for {len(candidates):,} candidates")

    # Load profiles in that spatial order in parallel batches. Only accept results
    # in the deterministic order; failed candidates are replaced by later locations.
    log(f"[4/6] Creating 365-DOY profiles; target sample={args.sample_size}...")
    accepted_profiles: dict[str, pd.DataFrame] = {}
    accepted_names: list[str] = []
    profile_failures = 0
    batch_size = max(workers * 2, 16)
    for offset in range(0, len(candidates), batch_size):
        batch = candidates[offset:offset + batch_size]
        with ThreadPoolExecutor(max_workers=min(workers, len(batch))) as pool:
            futures = [pool.submit(load_location_profile, item, common_keys, args.start_year, args.end_year, args.min_valid_doys) for item in batch]
            # Preserve spatial order despite parallel reads.
            batch_results = [future.result() for future in futures]
        for result in batch_results:
            if result["ok"]:
                accepted_names.append(result["name"])
                accepted_profiles[result["name"]] = result["profile"]
                if len(accepted_names) >= args.sample_size:
                    break
            else:
                profile_failures += 1
        log(f"  profile candidates inspected={min(offset + len(batch), len(candidates)):,}/{len(candidates):,}; "
            f"accepted={len(accepted_names)}/{args.sample_size}; failed/QC-rejected={profile_failures}; "
            f"elapsed={time.perf_counter()-started:.1f}s")
        if len(accepted_names) >= args.sample_size:
            break
    if len(accepted_names) < args.sample_size:
        raise RuntimeError(
            f"Only {len(accepted_names)} profiles passed QC; requested {args.sample_size}. "
            "No ranking table was written."
        )

    feature_names = [display_names[k] for k in common_keys]
    feature_spaces = build_feature_spaces(feature_names, min_size=2)
    log(f"  accepted spatial sample: {len(accepted_names)} locations")
    log(f"  combinatorial feature spaces: {len(feature_spaces)} from {len(feature_names)} variables")
    log(f"  first spaces: {[x[0] for x in feature_spaces[:min(8, len(feature_spaces))]]}")
    expected_trials = len(accepted_names) * len(feature_spaces) * len(args.k_values)
    log(f"[5/6] Scoring {expected_trials:,} location × feature-space × K trials...")

    location_results: list[pd.DataFrame] = []
    score_start = time.perf_counter()
    completed = 0
    # Keep BLAS/OpenMP at one native thread per job; location-level threads provide
    # the outer parallelism and avoid nested oversubscription.
    with threadpool_limits(limits=1):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    score_one_location, name, accepted_profiles[name], feature_spaces,
                    args.k_values, args.min_cluster_size
                ): name
                for name in accepted_names
            }
            for future in as_completed(futures):
                name = futures[future]
                try:
                    result = future.result()
                    if not result.empty:
                        location_results.append(result)
                except Exception as exc:
                    log(f"  [LOCATION SCORE ERROR] {name}: {type(exc).__name__}: {exc}")
                completed += 1
                if completed % 5 == 0 or completed == len(accepted_names):
                    log(f"  scored locations {completed}/{len(accepted_names)}; "
                        f"elapsed={time.perf_counter()-score_start:.1f}s")

    ranked = aggregate_rank_table(location_results, args.sample_size)
    log(f"[6/7] Feature-space ranking complete: {len(ranked)} combinations")

    # Pairwise dependence uses exactly the same accepted spatial sample and the
    # same 365-DOY profiles as the clustering audit. Each location is analysed
    # independently; national summaries are then calculated across locations.
    log("[7/7] Computing pairwise Spearman and distance correlation across sampled profiles...")
    correlation_results: list[pd.DataFrame] = []
    correlation_start = time.perf_counter()
    correlation_workers = max(1, min(workers, 8))  # bound distance-matrix memory
    correlation_completed = 0
    with threadpool_limits(limits=1):
        with ThreadPoolExecutor(max_workers=correlation_workers) as pool:
            futures = {
                pool.submit(
                    pairwise_dependence_one_location,
                    name,
                    accepted_profiles[name],
                    feature_names,
                ): name
                for name in accepted_names
            }
            for future in as_completed(futures):
                name = futures[future]
                try:
                    result = future.result()
                    if not result.empty:
                        correlation_results.append(result)
                except Exception as exc:
                    log(f"  [PAIRWISE DEPENDENCE ERROR] {name}: {type(exc).__name__}: {exc}")
                correlation_completed += 1
                if correlation_completed % 10 == 0 or correlation_completed == len(accepted_names):
                    log(
                        f"  dependence locations {correlation_completed}/{len(accepted_names)}; "
                        f"elapsed={time.perf_counter()-correlation_start:.1f}s"
                    )

    pairwise_summary = aggregate_pairwise_dependence(correlation_results, args.sample_size)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.correlation_output:
        correlation_output_path = Path(args.correlation_output)
    else:
        correlation_output_path = output_path.with_name(
            "panindia_pairwise_variable_dependence.csv"
        )
    correlation_output_path.parent.mkdir(parents=True, exist_ok=True)

    ranked.to_csv(output_path, index=False, float_format="%.8f")
    pairwise_summary.to_csv(correlation_output_path, index=False, float_format="%.8f")

    log("=" * 92)
    log("FINAL RANKED FEATURE-SPACE TABLE")
    log(ranked.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    log("FINAL PAIRWISE VARIABLE-DEPENDENCE SUMMARY")
    log(pairwise_summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    log(f"Ranked feature-space output : {output_path}")
    log(f"Pairwise dependence output  : {correlation_output_path}")
    log(f"Total elapsed: {time.perf_counter()-started:.1f}s")
    log("Clustering score: equal-weight mean of per-location min-max(Silhouette), min-max(CH), and inverse min-max(DB); average across eligible K then arithmetic mean across locations.")
    log("Pairwise correlations: per-location Spearman rho and biased sample dCor across the 365 smoothed DOYs, then national summaries across locations; no p-values are calculated.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted by user.", file=sys.stderr, flush=True)
        raise SystemExit(130)
