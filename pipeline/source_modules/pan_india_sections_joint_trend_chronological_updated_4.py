"""CANONICAL MODULE 3 — PAN-INDIA SECTIONS 3–4 AND TABLE II (legacy filename suffix _4.py)
Purpose: derive dynamic regional seasons, chronological transitions, annual boundary diagnostics and trend summaries for the 1981–2025 Pan-India analysis.
Inputs: per-location hourly ERA5 CSVs, location metadata and India boundary GeoJSON; timestamps are used directly as already IST.
Outputs: pooled/location-level season-boundary tables, K-selection and segmentation audits, trend tables, maps/figures and per-location diagnostics.
Method: embedded standalone Section-0 foundation; daily-mean temperature and daily-summed rainfall; fixed Temp+Rain feature space with dynamic K and chronological segmentation; identify core winter/summer/monsoon and adjacent pre-/post-monsoon transitions. Section 3's volatility-adaptive segment count is not the number of named seasons. Its own cluster-size guard is >=4 profile points. Report trends only when both Hamed–Rao MMK and Yue–Wang TFPW-MK p<0.05; report original-series Sen slope after this joint gate; no bootstrap CIs or ITA.
Execution/dependency: independent raw-data branch; summary writer consumes selected Section 3–4/Table-II CSV outputs. Its helper implementations are embedded and are not imported from other modules.

SOURCE MODULE DESCRIPTION
-------------------------
Reviewed standalone Pan-India Sections 3–4 and Table II for Dynamic Regional Seasons Beyond the Fixed Calendar.

Runs directly; required Section 0 imports, helpers and workspace bindings are embedded. Sections 2 and 6 are intentionally omitted. Source
timestamps are treated as already in IST. Daily features are daily-mean temperature
and daily-summed rainfall. Every reported trend requires both MMK and TFPW-MK p < 0.05;
Sen slopes are reported as confirmed trends only after that joint gate. Bootstrap CIs
and ITA trend reporting are disabled. Existing plot geometry and colour families remain.
"""
# UPDATED SECTIONS 3–4 + TABLE II — 6 November 2026 (standalone; monsoon-gate review)
# Fully standalone; embeds required Section 0 foundations. Section 2 is intentionally excluded.
# Section 3 reports volatility-adaptive chronological segment counts (K is not season count).
# Section 4 identifies core winter/summer/monsoon plus adjacent transition segments.

# -*- coding: utf-8 -*-


# ============================================================================
# EMBEDDED SECTION 0 FOUNDATION — required to run Sections 3–4 and Table II standalone
# ============================================================================
# The original notebook expected these names to have been defined by Section 0.
# They are now bundled here so this script can be executed directly.

import os
import json
import math
import warnings
import traceback
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.stats import norm, rankdata

import matplotlib
matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FuncFormatter

import seaborn as sns
import geopandas as gpd
from shapely.geometry import box
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from PIL import Image

try:
    import imageio.v2 as imageio
except ImportError:
    try:
        import imageio
    except ImportError:
        imageio = None

try:
    from kneed import KneeLocator
    try:
        from kneed.shape_detector import find_shape
    except ImportError:
        from kneed import find_shape
except ImportError:
    KneeLocator = None
    find_shape = None

warnings.filterwarnings("ignore")

# --- Workspace paths. Override CLIMATOLOGY_WORKSPACE / CLIMATE_OUTPUT_DIR as needed.
WORKSPACE = os.environ.get("CLIMATOLOGY_WORKSPACE", "/home/administrator/pg_era5_workspace")
DATA_DIR = os.environ.get("CLIMATOLOGY_DAILY_INPUT_DIR", os.path.join(WORKSPACE, "extracted_csvs"))
LOCS_PATH = os.environ.get("CLIMATOLOGY_LOCS_CSV", os.path.join(WORKSPACE, "sampled_1000_locations.csv"))
GEOJSON = os.environ.get("CLIMATOLOGY_GEOJSON", os.path.join(WORKSPACE, "india-composite.geojson"))
OLD_DAILY_CACHE = os.environ.get("CLIMATE_DAILY_CACHE_DIR", os.path.join(WORKSPACE, "new_run", "outputs_1000", "_daily_cache"))
OUT_1000 = os.environ.get("MODULE3_AUX_OUTPUT_DIR", os.path.join(WORKSPACE, "new_run", "module_3_seasonal_trends", "auxiliary"))
OUT = os.environ.get("CLIMATE_OUTPUT_DIR", os.path.join(WORKSPACE, "new_run", "module_3_seasonal_trends"))
PER_LOC_DIR = os.path.join(OUT, "_per_location")
for _directory in (OUT, OUT_1000, PER_LOC_DIR):
    os.makedirs(_directory, exist_ok=True)

N_JOBS = max(1, int(os.environ.get("CLIMATE_N_JOBS", max(1, (os.cpu_count() or 2) - 2))))
TREND_BOOTSTRAP_CI = False
SECTION4_TREND_BOOTSTRAP_REPS = 0
SHOW_PLOTS = os.environ.get("CLIMATE_SHOW_PLOTS", "0").strip().lower() in {"1", "true", "yes"}

# Preserve the supplied project's palettes and trend-map conventions.
SEASON_COLORS = {
    2: "#87CEEB", 3: "#6BAED6", 4: "#4E829C", 5: "#3A6276",
    6: "#274351", 7: "#14242C", 8: "#081014",
}
SEASON_COLOR_LIST = [SEASON_COLORS[k] for k in range(2, 9)]
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("seq_elev", ["skyblue", "darkblue", "black"])
DIVERGENT_CMAP = "RdBu_r"

# Required input tables and map are loaded once here, rather than inherited from a notebook.
if not os.path.isfile(LOCS_PATH):
    raise FileNotFoundError(
        f"Location table not found: {LOCS_PATH}. Set CLIMATOLOGY_LOCS_CSV or CLIMATOLOGY_WORKSPACE."
    )
locs = pd.read_csv(LOCS_PATH)
_required_location_cols = {"name", "lat", "long"}
_missing_location_cols = sorted(_required_location_cols.difference(locs.columns))
if _missing_location_cols:
    raise KeyError(f"Location table {LOCS_PATH} is missing columns: {_missing_location_cols}")
locs["name"] = locs["name"].astype(str).str.strip()
if not os.path.isfile(GEOJSON):
    raise FileNotFoundError(
        f"India boundary file not found: {GEOJSON}. Set CLIMATOLOGY_GEOJSON or CLIMATOLOGY_WORKSPACE."
    )
india_map = gpd.read_file(GEOJSON)
if india_map.empty:
    raise ValueError(f"India boundary file contains no features: {GEOJSON}")
if india_map.crs is not None:
    india_map = india_map.to_crs("EPSG:4326")


def to_365_doy(times):
    """Literal Gregorian DOY: retain Feb 29 as 60; exclude only DOY 366."""
    dt = pd.to_datetime(pd.Series(times), errors="coerce")
    doy = dt.dt.dayofyear.astype(float)
    return doy.where(doy.le(365))


def circular_phase_mask(start_doy, end_doy, doys):
    """Inclusive circular mask on literal DOY 1..365; handles a New Year crossing."""
    values = pd.to_numeric(pd.Series(doys), errors="coerce").to_numpy(dtype=float)
    try:
        start, end = float(start_doy), float(end_doy)
    except (TypeError, ValueError, OverflowError):
        return np.zeros(len(values), dtype=bool)
    if not (np.isfinite(start) and np.isfinite(end)):
        return np.zeros(len(values), dtype=bool)
    start_i, end_i = int(round(start)), int(round(end))
    if not (1 <= start_i <= 365 and 1 <= end_i <= 365):
        return np.zeros(len(values), dtype=bool)
    valid = np.isfinite(values) & (values >= 1) & (values <= 365)
    span = (end_i - start_i) % 365 + 1
    delta = np.zeros(len(values), dtype=int)
    delta[valid] = (values[valid].astype(int) - start_i) % 365
    return valid & (delta < span)


def trend_norm(values, center=0.0):
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    vmax = np.nanpercentile(np.abs(vals - center), 98) if len(vals) else 1.0
    vmax = max(float(vmax), 1e-6)
    return "RdBu_r", mpl.colors.TwoSlopeNorm(vmin=center - vmax, vcenter=center, vmax=center + vmax), "both", None


def select_optimal_k(
    X, *, k_values=range(2, 9), min_cluster_size=None,
    min_cluster_size_floor=4, min_cluster_fraction=0.0,
    scale=True, random_state=42, n_init=10, max_iter=300,
):
    """Select K exclusively by an automatically detected inertia knee.

    The only candidate eligibility filter is the prescribed minimum cluster-size
    guard. Because Sections 3 and 4 both use the fixed Temp + Rain feature space,
    Silhouette, Calinski-Harabasz and Davies-Bouldin scores are neither calculated
    nor used. No fallback K is selected when the knee is absent.
    """
    if KneeLocator is None or find_shape is None:
        raise ImportError("Dynamic K selection requires 'kneed'. Install it with: pip install kneed")
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 4 or X.shape[1] < 1 or not np.isfinite(X).all():
        raise ValueError("X must be a finite two-dimensional matrix with at least four rows")
    if min_cluster_size is None:
        required_n = max(int(min_cluster_size_floor), int(math.ceil(float(min_cluster_fraction) * len(X))))
    else:
        required_n = max(int(min_cluster_size), int(min_cluster_size_floor), int(math.ceil(float(min_cluster_fraction) * len(X))))
    if required_n < 1:
        raise ValueError("The minimum cluster size must be positive")
    scaler = StandardScaler() if scale else None
    X_scaled = scaler.fit_transform(X) if scaler is not None else X.copy()
    rows = []
    distinct = np.unique(X_scaled, axis=0).shape[0]
    max_feasible = min(len(X_scaled) - 1, distinct)
    for k in sorted(set(int(v) for v in k_values)):
        row = {
            "k": k, "n_samples": int(len(X_scaled)),
            "smallest_cluster_n": np.nan,
            "min_cluster_size_required": int(required_n),
            "inertia": np.nan,
            "eligible_cluster_size": False,
            "rejection_reason": "",
        }
        if k < 2 or k > max_feasible:
            row["rejection_reason"] = "k infeasible for sample/distinct-row count"
            rows.append(row)
            continue
        try:
            model_k = KMeans(n_clusters=k, random_state=random_state, n_init=n_init, max_iter=max_iter)
            labels = model_k.fit_predict(X_scaled)
            counts = np.bincount(labels, minlength=k)
            row["inertia"] = float(model_k.inertia_)
            row["smallest_cluster_n"] = int(counts.min())
            row["eligible_cluster_size"] = bool(counts.min() >= required_n)
            if not row["eligible_cluster_size"]:
                row["rejection_reason"] = f"smallest cluster {counts.min()} < required {required_n}"
        except Exception as exc:
            row["rejection_reason"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    diagnostics = pd.DataFrame(rows)
    diagnostics["eligible_for_knee"] = (
        diagnostics["eligible_cluster_size"].fillna(False).astype(bool)
        & np.isfinite(pd.to_numeric(diagnostics["inertia"], errors="coerce"))
    )
    diagnostics["selected_k_by_knee"] = False
    diagnostics["knee_status"] = np.where(
        diagnostics["eligible_for_knee"], "eligible_not_selected", "not_eligible"
    )

    candidates = diagnostics.loc[diagnostics["eligible_for_knee"]].sort_values("k")
    result = {
        "selected_k": None, "diagnostics": diagnostics, "status": "no_knee_found",
        "message": "No defensible inertia knee was identified; no fallback K was used.",
        "model": None, "scaler": scaler, "X_scaled": X_scaled,
        "curve": None, "direction": None,
    }
    if len(candidates) < 3:
        result.update(
            status="insufficient_eligible_k",
            message=f"Only {len(candidates)} eligible K values; at least three are required.",
        )
        result["diagnostics"] = diagnostics
        return result

    x = candidates["k"].to_numpy(dtype=int)
    y = candidates["inertia"].to_numpy(dtype=float)
    try:
        direction, curve = find_shape(x, y)
        locator = KneeLocator(x, y, curve=curve, direction=direction)
        result.update(curve=curve, direction=direction)
        knee = locator.knee
        if knee is None or int(knee) not in set(x.tolist()):
            result["message"] = "KneeLocator found no knee among eligible K values; no fallback K was used."
            result["diagnostics"] = diagnostics
            return result
        selected_k = int(knee)
        final_model = KMeans(n_clusters=selected_k, random_state=random_state, n_init=n_init, max_iter=max_iter)
        final_model.fit(X_scaled)
        final_counts = np.bincount(final_model.labels_, minlength=selected_k)
        if int(final_counts.min()) < required_n:
            result.update(
                status="selected_k_failed_cluster_guard",
                message="The final refit failed the minimum cluster-size guard.",
            )
            result["diagnostics"] = diagnostics
            return result
        diagnostics.loc[diagnostics["k"].eq(selected_k), "selected_k_by_knee"] = True
        diagnostics.loc[diagnostics["k"].eq(selected_k), "knee_status"] = "selected"
        result.update(
            selected_k=selected_k, status="ok",
            message=f"Selected K={selected_k} by inertia elbow ({curve}/{direction}).",
            model=final_model,
        )
    except Exception as exc:
        result.update(status="knee_detection_error", message=f"{type(exc).__name__}: {exc}")
    result["diagnostics"] = diagnostics
    return result


# --- Shared annual-trend engine (Sen + Hamed-Rao MMK + Yue-Wang TFPW-MK).
@dataclass
class TrendDiagnostics:
    estimates: pd.DataFrame
    tests: pd.DataFrame
    transformed_series: pd.DataFrame
    warnings: list
    time_unit: str = "year"
    alpha: float = 0.05


def _sen_slope(x, y, max_pairs=5_000_000):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    pair_count = n * (n - 1) // 2
    if pair_count > max_pairs:
        raise ValueError(f"Exact Sen slope needs {pair_count:,} pairwise slopes; max_pairs={max_pairs:,}.")
    i, j = np.triu_indices(n, k=1)
    return float(np.median((y[j] - y[i]) / (x[j] - x[i])))


def _sen_intercept(x, y, slope):
    return float(np.median(np.asarray(y, dtype=float) - slope * np.asarray(x, dtype=float)))


def _mk_s_and_var(y):
    y = np.asarray(y, dtype=float)
    n = y.size
    s = 0.0
    for i in range(n - 1):
        s += float(np.sign(y[i + 1:] - y[i]).sum())
    _, counts = np.unique(y, return_counts=True)
    tie_term = np.sum(counts * (counts - 1) * (2 * counts + 5))
    var_s = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0
    tau_den = n * (n - 1) / 2.0
    tau = float(s / tau_den) if tau_den else np.nan
    return float(s), float(max(var_s, 0.0)), tau


def _acf_biased(values, nlags):
    v = np.asarray(values, dtype=float)
    v = v - np.mean(v)
    denom = float(np.dot(v, v))
    if denom <= 0:
        out = np.zeros(nlags + 1, dtype=float)
        out[0] = 1.0
        return out
    out = np.empty(nlags + 1, dtype=float)
    out[0] = 1.0
    for lag in range(1, nlags + 1):
        out[lag] = np.dot(v[:-lag], v[lag:]) / denom
    return out


def _mk_test(y, alpha=0.05, variance_factor=1.0):
    s, var_s, tau = _mk_s_and_var(y)
    adj_var = var_s * max(float(variance_factor), 1e-12)
    if adj_var <= 0 or s == 0:
        z, p = 0.0, 1.0
    elif s > 0:
        z = (s - 1.0) / np.sqrt(adj_var)
        p = float(2 * norm.sf(abs(z)))
    else:
        z = (s + 1.0) / np.sqrt(adj_var)
        p = float(2 * norm.sf(abs(z)))
    return {"S": float(s), "z": float(z), "p_value": float(p), "kendall_tau": float(tau)}


def _hamed_rao_mmk(y, slope_per_step, alpha=0.05):
    n = len(y)
    s, base_var, tau = _mk_s_and_var(y)
    if n < 3 or base_var <= 0:
        return _mk_test(y, alpha)
    detrended = np.asarray(y, dtype=float) - np.arange(1, n + 1, dtype=float) * slope_per_step
    ranks = rankdata(detrended, method="average")
    acf = _acf_biased(ranks, nlags=n - 1)
    bound = norm.ppf(1 - alpha / 2) / np.sqrt(n)
    terms = [(n-k)*(n-k-1)*(n-k-2)*acf[k] for k in range(1, n) if abs(acf[k]) > bound]
    sn = float(np.sum(terms)) if terms else 0.0
    correction = 1.0 + (2.0 / (n * (n-1) * (n-2))) * abs(sn)
    result = _mk_test(y, alpha, variance_factor=correction)
    result["kendall_tau"] = tau
    return result


def _tfpw_test(y, slope_per_step, alpha=0.05):
    n = len(y)
    trend = np.arange(1, n + 1, dtype=float) * slope_per_step
    detrended = np.asarray(y, dtype=float) - trend
    acf1 = float(_acf_biased(detrended, nlags=1)[1])
    whitened = detrended[1:] - acf1 * detrended[:-1]
    restored = whitened + np.arange(1, n, dtype=float) * slope_per_step
    test = _mk_test(restored, alpha)
    test["lag1_autocorrelation_detrended"] = acf1
    test["n_tested"] = int(len(restored))
    return test


def analyze_trends(y, time=None, *, alpha=0.05, max_pairs=5_000_000,
                   require_regular_spacing=True, bootstrap_reps=0, random_state=42):
    """Return original-series Sen slope and the two autocorrelation-aware MK p-values.

    `bootstrap_reps` and `random_state` are accepted for compatibility with the
    notebook helpers; bootstrap intervals are deliberately not calculated.
    Tests are suppressed for missing/irregular annual observations.
    """
    raw = np.asarray(pd.to_numeric(pd.Series(y), errors="coerce"), dtype=float)
    n0 = len(raw)
    if time is None:
        x = np.arange(n0, dtype=float)
    else:
        x = np.asarray(pd.to_numeric(pd.Series(time), errors="coerce"), dtype=float)
        if len(x) != n0:
            raise ValueError("time and y must have equal lengths")
    mask = np.isfinite(raw) & np.isfinite(x)
    yy, xx = raw[mask], x[mask]
    if len(yy) < 2 or np.any(np.diff(xx) <= 0):
        raise ValueError("At least two finite observations with strictly increasing time are required")
    slope = _sen_slope(xx, yy, max_pairs=max_pairs)
    intercept = _sen_intercept(xx, yy, slope)
    estimates = pd.DataFrame(
        {"estimate": [slope, intercept]},
        index=["sen_slope_original", "sen_intercept_original"],
    )
    equally_spaced = len(xx) >= 8 and np.allclose(np.diff(xx), np.diff(xx)[0], rtol=1e-8, atol=1e-10)
    if len(mask) != int(mask.sum()) or (n0 > 1 and not np.all(np.diff(np.flatnonzero(mask)) == 1)):
        equally_spaced = False
    warnings_out = []
    if not equally_spaced:
        if require_regular_spacing:
            raise ValueError("MMK/TFPW-MK require a complete equally spaced series; missing/irregular years were detected")
        warnings_out.append("MMK/TFPW-MK suppressed because the annual series is incomplete or irregularly spaced")
    rows = []
    if equally_spaced:
        slope_step = _sen_slope(np.arange(len(yy), dtype=float), yy, max_pairs=max_pairs)
        mmk = _hamed_rao_mmk(yy, slope_step, alpha)
        tfpw = _tfpw_test(yy, slope_step, alpha)
        for label, result in (("Modified Mann-Kendall (Hamed-Rao)", mmk),
                              ("Trend-free pre-whitening MK (TFPW-MK)", tfpw)):
            p = float(result["p_value"])
            rows.append({
                "method": label, "p_value": p, "z": float(result["z"]),
                "kendall_tau": float(result["kendall_tau"]),
                "significant": bool(np.isfinite(p) and p < alpha),
                "trend": "increasing" if result["kendall_tau"] > 0 else "decreasing" if result["kendall_tau"] < 0 else "no trend",
            })
    else:
        for label in ("Modified Mann-Kendall (Hamed-Rao)", "Trend-free pre-whitening MK (TFPW-MK)"):
            rows.append({"method": label, "p_value": np.nan, "z": np.nan, "kendall_tau": np.nan,
                         "significant": False, "trend": "not_tested"})
    tests = pd.DataFrame(rows).set_index("method")
    transformed = pd.DataFrame({"time_numeric": xx, "observed": yy,
                                "sen_fitted_original": intercept + slope * xx})
    return TrendDiagnostics(estimates, tests, transformed, warnings_out)

# Resolve the locations/map as explicit module globals (no notebook namespace required).
records = []
print(f"[Canonical Module 3 | Sections 3–4 and Table II] Workspace: {WORKSPACE}")
print(f"[Canonical Module 3 | Sections 3–4 and Table II] Daily inputs: {DATA_DIR}")
print(f"[Canonical Module 3 | Sections 3–4 and Table II] Outputs: {OUT}")
print(f"[Canonical Module 3 | Sections 3–4 and Table II] Workers: {N_JOBS}")


r"""---
## 3. Fig 2 — How Many Chronological Climate-Regime Segments Does India Exhibit? (1981–2025)

Section 3 reports the number of **valid chronological segments** in each location's
365-day climatological cycle. It does NOT equate K-Means cluster count K with the
number of chronological segments. K is retained as a separate model diagnostic.
Daily mean temperature and daily summed rainfall are used throughout. K is selected
by the shared inertia-knee method (`find_shape` + `KneeLocator`, k=2..8). After K-Means,
the volatility-adaptive window is calculated from raw consecutive cluster-run lengths;
this same window is used for circular membership smoothing and as the strict segment
validity threshold (duration must be greater than W). Short fragments are merged into
an adjacent regime using smoothed-membership support. The first and last DOY runs are
counted as one circular segment when their cluster IDs match.

"""

# ==============================================================================
# SECTION 3.1 — Daily data, dynamic-k fitting, volatility-adaptive segmentation
# ==============================================================================
SECTION3_CACHE_VERSION = "chronological_segments_adaptive_window_v4_min4_kneedle_jointtrend_20261106"
SECTION3_YEARS = list(range(1981, 2026))
SECTION3_K_RANGE = range(2, 9)
SECTION3_MIN_VALID_DOYS = 300
SECTION3_PROFILE_SMOOTH_DAYS = 7


def load_daily(name):
    """Load hourly source data and return daily mean temperature + daily total rain.

    Input timestamps are treated as already in IST. No timezone conversion or
    clock-hour filtering is applied. Feb 29 is retained at literal DOY 60; only
    leap-year DOY 366 is excluded from the 365-row seasonal profile.
    """
    csv_path = f"{DATA_DIR}/{name}.csv"
    pkl_path = f"{OLD_DAILY_CACHE}/{name}.pkl"
    if os.path.exists(pkl_path) and os.path.exists(csv_path) and os.path.getmtime(pkl_path) >= os.path.getmtime(csv_path):
        try:
            cached = pd.read_pickle(pkl_path)
            if {"time", "temperature_2m_celsius", "precipitation_mm"}.issubset(cached.columns):
                cached = cached.copy()
                cached["time"] = pd.to_datetime(cached["time"], errors="coerce")
                cached = cached.dropna(subset=["time"])
                cached = cached.loc[cached["time"].dt.year.between(1981, 2025)]
                cached["Year"] = cached["time"].dt.year.astype(int)
                cached["DOY365"] = to_365_doy(cached["time"]).to_numpy()
                return cached.reset_index(drop=True)
        except Exception:
            pass
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Daily-source CSV not found: {csv_path}")
    raw = pd.read_csv(csv_path)
    if "timestamp_ist" in raw.columns and "time" not in raw.columns:
        raw = raw.rename(columns={"timestamp_ist": "time"})
    if "time" not in raw.columns:
        raise KeyError(f"{csv_path} must contain 'time' or 'timestamp_ist'.")
    raw["time"] = (
        pd.to_datetime(raw["time"], unit="s", errors="coerce")
        if pd.api.types.is_numeric_dtype(raw["time"])
        else pd.to_datetime(raw["time"], errors="coerce")
    )
    raw = raw.dropna(subset=["time"])
    raw = raw.loc[raw["time"].dt.year.between(1981, 2025)].copy()
    required = ["temperature_2m_celsius", "precipitation_mm"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise KeyError(f"{csv_path} missing required daily-aggregation columns: {missing}")
    for col in required:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.set_index("time").sort_index()
    daily = raw.resample("D").agg({
        "temperature_2m_celsius": "mean",
        "precipitation_mm": lambda s: s.sum(min_count=1),
    }).dropna(subset=required).reset_index()
    daily["Year"] = daily["time"].dt.year.astype(int)
    daily["DOY365"] = to_365_doy(daily["time"]).to_numpy()
    return daily.sort_values("time").reset_index(drop=True)


def _s3_circular_smooth(values, window):
    """Circular centered moving average; DOY 365 and DOY 1 are neighbours."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        return arr.copy()
    w = max(1, int(window))
    if w % 2 == 0:
        w += 1
    if w == 1:
        return arr.copy()
    half = w // 2
    extended = np.concatenate([arr[-half:], arr, arr[:half]])
    return pd.Series(extended).rolling(w, center=True, min_periods=w).mean().to_numpy()[half:half + len(arr)]


def _s3_profile_from_daily(daily):
    """Build a 365-row DOY climatology from daily observations, retaining Feb 29."""
    if daily is None or daily.empty:
        return None, 0
    d = daily.copy()
    if "DOY365" not in d.columns:
        d["DOY365"] = to_365_doy(d["time"]).to_numpy()
    d = d.dropna(subset=["DOY365", "temperature_2m_celsius", "precipitation_mm"])
    d = d.loc[d["DOY365"].between(1, 365)].copy()
    if d.empty:
        return None, 0
    features = ["temperature_2m_celsius", "precipitation_mm"]
    profile = d.groupby("DOY365")[features].mean().reindex(range(1, 366))
    observed = int(profile.dropna(subset=features).shape[0])
    if observed < SECTION3_MIN_VALID_DOYS:
        return None, observed
    # Circular interpolation only fills missing climatological DOY bins after the
    # explicit 300-observed-day eligibility check.
    pad = 40
    ext = pd.concat([profile.iloc[-pad:], profile, profile.iloc[:pad]], axis=0)
    ext = ext.interpolate(method="linear", limit_direction="both")
    profile = ext.iloc[pad:pad + 365].copy()
    profile.index = pd.Index(range(1, 366), name="DOY365")
    if profile[features].isna().any().any() or not np.isfinite(profile[features].to_numpy(float)).all():
        return None, observed
    return profile, observed


def _s3_linear_segments(labels):
    """Return linear DOY runs; the year seam is kept explicit for winter testing."""
    lab = np.asarray(labels, dtype=int)
    if lab.size == 0:
        return []
    starts = np.r_[0, np.flatnonzero(lab[1:] != lab[:-1]) + 1]
    ends = np.r_[starts[1:], len(lab)]
    out = []
    for s, e in zip(starts, ends):
        idx = np.arange(int(s), int(e), dtype=int)
        out.append({"cluster_id": int(lab[s]), "indices": idx,
                    "start_doy": int(s + 1), "end_doy": int(e),
                    "duration_days": int(e - s)})
    return out


def _s3_circular_raw_run_lengths(labels):
    """Raw K-Means run lengths, joining matching first/last IDs for volatility."""
    runs = _s3_linear_segments(labels)
    if len(runs) > 1 and runs[0]["cluster_id"] == runs[-1]["cluster_id"]:
        lengths = [r["duration_days"] for r in runs[1:-1]]
        lengths.append(runs[0]["duration_days"] + runs[-1]["duration_days"])
        return lengths
    return [r["duration_days"] for r in runs]


def _s3_dynamic_window(raw_labels):
    """Exact volatility rule recovered from extract_climate_regimes()."""
    run_lengths = _s3_circular_raw_run_lengths(raw_labels)
    if not run_lengths:
        raise ValueError("Cannot infer adaptive window from an empty cluster sequence.")
    dynamic_window = max(15, min(31, int(np.median(run_lengths) * 4)))
    if dynamic_window % 2 == 0:
        dynamic_window += 1
    return int(dynamic_window), run_lengths


def _s3_adaptive_segment_labels(raw_labels, temperature, rainfall):
    """Apply adaptive circular membership smoothing and merge every run with length <= W.

    W is calculated from the *raw* K-Means daily label sequence. Circular one-vs-rest
    membership means use this same W. A final segment is valid only when duration > W.
    Short runs are merged into one of their two neighbouring cluster IDs, choosing the
    neighbour with the greatest mean smoothed membership over the short run. Ties use
    the longer neighbouring run. The first and last runs are treated as circular
    neighbours for consolidation, but remain separate linear records for winter's
    explicit first/last-segment test.
    """
    raw = np.asarray(raw_labels, dtype=int)
    temp = np.asarray(temperature, dtype=float)
    rain = np.asarray(rainfall, dtype=float)
    if raw.ndim != 1 or temp.size != raw.size or rain.size != raw.size or raw.size != 365:
        raise ValueError("Adaptive segmentation expects 365 labels, temperatures and rainfall values.")
    if not np.isfinite(temp).all() or not np.isfinite(rain).all():
        raise ValueError("Adaptive segmentation requires finite daily Temp and Rain values.")

    dynamic_window, raw_run_lengths = _s3_dynamic_window(raw)
    cluster_ids = np.sort(np.unique(raw))
    membership = np.vstack([
        _s3_circular_smooth((raw == cid).astype(float), dynamic_window)
        for cid in cluster_ids
    ]).T
    labels = cluster_ids[np.argmax(membership, axis=1)].astype(int)

    def _merge_short_once(current):
        runs = _s3_linear_segments(current)
        if len(runs) <= 1:
            return current, False
        # If the same regime occupies both ends of the calendar, their combined
        # circular duration is tested as one segment.
        if runs[0]["cluster_id"] == runs[-1]["cluster_id"]:
            edge_len = runs[0]["duration_days"] + runs[-1]["duration_days"]
            if edge_len <= dynamic_window:
                edge_idx = np.r_[runs[0]["indices"], runs[-1]["indices"]]
                neighbour_runs = [r for r in (runs[1], runs[-2]) if r["cluster_id"] != runs[0]["cluster_id"]]
                candidate_ids = list(dict.fromkeys(r["cluster_id"] for r in neighbour_runs))
                if candidate_ids:
                    scores = {cid: float(np.mean(membership[edge_idx, np.where(cluster_ids == cid)[0][0]])) for cid in candidate_ids}
                    best = max(candidate_ids, key=lambda cid: (scores[cid], max((r["duration_days"] for r in neighbour_runs if r["cluster_id"] == cid), default=0)))
                    current[edge_idx] = int(best)
                    return current, True
        # Merge one short non-combined run per iteration, then recompute all runs.
        for i, run in enumerate(runs):
            is_joined_edge = (i == 0 or i == len(runs) - 1) and len(runs) > 1 and runs[0]["cluster_id"] == runs[-1]["cluster_id"]
            if is_joined_edge:
                continue
            if run["duration_days"] > dynamic_window:
                continue
            left = runs[(i - 1) % len(runs)]
            right = runs[(i + 1) % len(runs)]
            candidate_ids = list(dict.fromkeys([left["cluster_id"], right["cluster_id"]]))
            candidate_ids = [cid for cid in candidate_ids if cid != run["cluster_id"]]
            if not candidate_ids:
                continue
            idx = run["indices"]
            scores = {cid: float(np.mean(membership[idx, np.where(cluster_ids == cid)[0][0]])) for cid in candidate_ids}
            neighbour_length = {
                cid: max([r["duration_days"] for r in (left, right) if r["cluster_id"] == cid], default=0)
                for cid in candidate_ids
            }
            best = max(candidate_ids, key=lambda cid: (scores[cid], neighbour_length[cid]))
            current[idx] = int(best)
            return current, True
        return current, False

    # Each successful iteration removes at least one boundary, so the 365-step guard
    # is a defensive protection against an inconsistent label sequence.
    merge_iterations = 0
    for _ in range(365):
        labels, changed = _merge_short_once(labels.copy())
        if not changed:
            break
        merge_iterations += 1
    final_runs = _s3_linear_segments(labels)
    short_final = []
    for i, run in enumerate(final_runs):
        if len(final_runs) > 1 and i in (0, len(final_runs) - 1) and final_runs[0]["cluster_id"] == final_runs[-1]["cluster_id"]:
            continue
        if run["duration_days"] <= dynamic_window:
            short_final.append(run["duration_days"])
    if len(final_runs) > 1 and final_runs[0]["cluster_id"] == final_runs[-1]["cluster_id"]:
        edge_duration = final_runs[0]["duration_days"] + final_runs[-1]["duration_days"]
        if edge_duration <= dynamic_window:
            short_final.append(edge_duration)
    if short_final:
        raise RuntimeError(f"Adaptive segmentation could not consolidate all short runs <= {dynamic_window} days: {short_final}")

    segments = []
    for run in final_runs:
        idx = run["indices"]
        segments.append({
            **run,
            "median_daily_temp_c": float(np.median(temp[idx])),
            "median_daily_rain_mm": float(np.median(rain[idx])),
            "mean_daily_temp_c": float(np.mean(temp[idx])),
            "mean_daily_rain_mm": float(np.mean(rain[idx])),
            "total_rain_mm": float(np.sum(rain[idx])),
            "is_first_linear_segment": bool(run is final_runs[0]),
            "is_last_linear_segment": bool(run is final_runs[-1]),
        })
    segment_count = len(final_runs)
    if len(final_runs) > 1 and final_runs[0]["cluster_id"] == final_runs[-1]["cluster_id"]:
        segment_count -= 1
    return {
        "labels": labels,
        "raw_labels": raw,
        "membership": membership,
        "segments": segments,
        "dynamic_window_days": int(dynamic_window),
        "minimum_valid_segment_days_exclusive": int(dynamic_window),
        "raw_run_lengths": [int(v) for v in raw_run_lengths],
        "merge_iterations": int(merge_iterations),
        "chronological_segment_count": int(segment_count),
        "short_final_segments": short_final,
    }


def _s3_fit_profile(profile, max_k=8):
    """Dynamically select K with the shared Kneedle selector and segment the fit."""
    features = ["temperature_2m_celsius", "precipitation_mm"]
    x_raw = profile[features].to_numpy(dtype=float)
    x_sm = np.column_stack([_s3_circular_smooth(x_raw[:, j], SECTION3_PROFILE_SMOOTH_DAYS) for j in range(2)])
    k_values = range(2, min(int(max_k), 8) + 1)
    selection = select_optimal_k(
        x_sm, k_values=k_values, min_cluster_size=None,
        min_cluster_size_floor=4, min_cluster_fraction=0.0,
        scale=True, random_state=42, n_init=10, max_iter=300,
    )
    if selection.get("selected_k") is None or selection.get("model") is None:
        return {"status": selection.get("status", "knee_not_found"), "selection": selection,
                "k": None, "segmentation": None}
    model = selection["model"]
    raw_labels = np.asarray(model.labels_, dtype=int)
    segmentation = _s3_adaptive_segment_labels(
        raw_labels,
        profile[features[0]].to_numpy(float),
        profile[features[1]].to_numpy(float),
    )
    return {"status": "ok", "selection": selection, "k": int(selection["selected_k"]),
            "model": model, "scaler": selection.get("scaler"),
            "segmentation": segmentation}


def _s3_year_profile(year_daily):
    """Return the annual daily profile on literal DOY 1..365."""
    return _s3_profile_from_daily(year_daily)


def process_location(name):
    """Compute pooled and annual chronological segment counts for one location."""
    out_path = f"{PER_LOC_DIR}/{name}.json"
    if os.path.exists(out_path):
        try:
            with open(out_path, encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("cache_version") == SECTION3_CACHE_VERSION:
                return cached
            print(f"[Section 3] Recomputing obsolete K-as-seasons cache for {name}.")
        except (OSError, json.JSONDecodeError):
            pass
    if not os.path.exists(f"{DATA_DIR}/{name}.csv"):
        return {"name": name, "error": "missing csv"}
    try:
        daily = load_daily(name)
        if daily.empty:
            raise ValueError("No daily observations available")
        full_profile, n_full = _s3_profile_from_daily(daily)
        if full_profile is None:
            raise ValueError(f"Pooled climatology has only {n_full} valid DOYs")
        pooled = _s3_fit_profile(full_profile)
        if pooled["k"] is None:
            raise ValueError(f"Pooled Kneedle selection failed: {pooled['status']}")
        # Annual diagnostics use the same literal 365-day convention as the
        # seasonal profiles: keep Feb 29 (DOY 60), exclude only DOY 366.
        annual_daily = daily.loc[pd.to_numeric(daily["DOY365"], errors="coerce").between(1, 365)].copy()
        annual = annual_daily.groupby("Year").agg(
            temp=("temperature_2m_celsius", "mean"),
            rain=("precipitation_mm", lambda s: s.sum(min_count=1)),
        )
        k_year, segments_year, windows_year, status_year = {}, {}, {}, {}
        segment_details_year = {}
        def _json_segment_rows(segmentation):
            rows = []
            for item in segmentation["segments"]:
                rows.append({k: (bool(v) if isinstance(v, (np.bool_,)) else v)
                             for k, v in item.items() if k != "indices"})
            return rows
        for year in SECTION3_YEARS:
            yd = daily.loc[daily["Year"].eq(year)].copy()
            profile, n_valid = _s3_year_profile(yd)
            if profile is None:
                k_year[str(year)] = None
                segments_year[str(year)] = None
                windows_year[str(year)] = None
                status_year[str(year)] = f"insufficient_valid_doys:{n_valid}"
                continue
            result = _s3_fit_profile(profile)
            if result["k"] is None:
                k_year[str(year)] = None
                segments_year[str(year)] = None
                windows_year[str(year)] = None
                status_year[str(year)] = str(result["status"])
                continue
            k_year[str(year)] = int(result["k"])
            segments_year[str(year)] = int(result["segmentation"]["chronological_segment_count"])
            windows_year[str(year)] = int(result["segmentation"]["dynamic_window_days"])
            status_year[str(year)] = "ok"
            segment_details_year[str(year)] = _json_segment_rows(result["segmentation"])
        pooled_seg = pooled["segmentation"]
        rec = {
            "name": str(name), "cache_version": SECTION3_CACHE_VERSION,
            "k_all": int(pooled["k"]),
            "chronological_segments_all": int(pooled_seg["chronological_segment_count"]),
            "dynamic_window_days_all": int(pooled_seg["dynamic_window_days"]),
            "minimum_valid_segment_days_exclusive_all": int(pooled_seg["minimum_valid_segment_days_exclusive"]),
            "raw_cluster_run_lengths_all": pooled_seg["raw_run_lengths"],
            "segment_details_all": _json_segment_rows(pooled_seg),
            "segment_details_year": segment_details_year,
            "segment_count_year": segments_year,
            "dynamic_window_year": windows_year,
            "k_year": k_year,
            "status_year": status_year,
            "annual_temp": {str(int(y)): float(v) for y, v in annual["temp"].items() if pd.notna(v)},
            "annual_rain": {str(int(y)): float(v) for y, v in annual["rain"].items() if pd.notna(v)},
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False)
        return rec
    except Exception as exc:
        return {"name": str(name), "error": f"{type(exc).__name__}: {exc}"}


if os.path.exists(LOCS_PATH):
    os.makedirs(PER_LOC_DIR, exist_ok=True)
    done_before = sum(1 for f in os.listdir(PER_LOC_DIR) if f.endswith(".json"))
    print(f"[Section 3] {done_before} location caches present; computing/revalidating on {N_JOBS} workers...")
    _s3_results = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(process_location)(n) for n in locs["name"])
    errors = [r for r in _s3_results if "error" in r]
    records = [r for r in _s3_results if "error" not in r]
    print(f"[Section 3] {len(records)} locations completed; {len(errors)} failed.")
    if errors:
        pd.DataFrame(errors).to_csv(f"{OUT}/fig2_chronological_segment_location_errors.csv", index=False)

    seasons = pd.DataFrame({
        "name": [r["name"] for r in records],
        "Optimal_Clusters_K": [r["k_all"] for r in records],
        "Chronological_Segments": [r["chronological_segments_all"] for r in records],
        "Dynamic_Window_Days": [r["dynamic_window_days_all"] for r in records],
        "Minimum_Valid_Segment_Days_Exclusive": [r["minimum_valid_segment_days_exclusive_all"] for r in records],
    }).merge(locs, on="name", how="inner")
    seasons["segment_fit_failed"] = seasons["Chronological_Segments"].isna()
    seasons.to_csv(f"{OUT}/fig2_chronological_segment_counts_temp_rain.csv", index=False)
    # Backward-compatible filename; the contents/title now correctly say segments, not seasons.
    seasons.to_csv(f"{OUT}/fig2_season_counts_temp_rain.csv", index=False)

    seasons_by_year = pd.DataFrame(
        [{"name": r["name"], **r["segment_count_year"]} for r in records],
        columns=None if records else ["name"],
    )
    year_cols = sorted([c for c in seasons_by_year.columns if c.isdigit()], key=int)
    seasons_by_year = seasons_by_year[["name"] + year_cols]
    seasons_by_year.to_csv(f"{OUT}/supp_chronological_segments_per_year_temp_rain.csv", index=False)
    # Separate diagnostic table: K is not a segment count.
    k_diagnostic_rows = []
    for r in records:
        for year, kval in r.get("k_year", {}).items():
            k_diagnostic_rows.append({"name": r["name"], "year": int(year), "selected_k": kval,
                                      "chronological_segments": r.get("segment_count_year", {}).get(year),
                                      "dynamic_window_days": r.get("dynamic_window_year", {}).get(year),
                                      "status": r.get("status_year", {}).get(year)})
        k_diagnostic_rows.append({"name": r["name"], "year": "pooled_1981_2025", "selected_k": r["k_all"],
                                  "chronological_segments": r["chronological_segments_all"],
                                  "dynamic_window_days": r["dynamic_window_days_all"], "status": "ok"})
    pd.DataFrame(k_diagnostic_rows).to_csv(f"{OUT}/fig2_cluster_k_vs_chronological_segment_diagnostics.csv", index=False)
    segment_detail_rows = []
    for r in records:
        for seg in r.get("segment_details_all", []):
            segment_detail_rows.append({"name": r["name"], "fit_period": "pooled_1981_2025",
                                        "selected_k": r.get("k_all"),
                                        "dynamic_window_days": r.get("dynamic_window_days_all"), **seg})
        for year, seg_rows in r.get("segment_details_year", {}).items():
            for seg in seg_rows:
                segment_detail_rows.append({"name": r["name"], "fit_period": f"year_{year}",
                                            "year": int(year),
                                            "selected_k": r.get("k_year", {}).get(str(year)),
                                            "dynamic_window_days": r.get("dynamic_window_year", {}).get(str(year)), **seg})
    pd.DataFrame(segment_detail_rows).to_csv(f"{OUT}/fig2_chronological_segment_details_temp_rain.csv", index=False)

# ==============================================================================
# SECTION 3.2 — India maps and annual supplementary GIFs (chronological segments)
# ==============================================================================
if "seasons" in globals() and not seasons.empty:
    df_s = seasons.dropna(subset=["Chronological_Segments"]).copy()
    df_s["Chronological_Segments"] = df_s["Chronological_Segments"].astype(int)
    pts = gpd.GeoDataFrame(df_s, geometry=gpd.points_from_xy(df_s["long"], df_s["lat"]), crs="EPSG:4326")
    pts = gpd.sjoin(pts, india_map, how="inner", predicate="intersects")
    if not pts.empty:
        counts = sorted(pts["Chronological_Segments"].unique().tolist())
        baseline = int(pts["Chronological_Segments"].mode().iloc[0])
        n_base = int((pts["Chronological_Segments"] == baseline).sum())
        # Preserve the established blue sequential season-count palette.
        _season_palette = globals().get("SEASON_COLORS", {
            2: "#87CEEB", 3: "#6BAED6", 4: "#4E829C", 5: "#3A6276",
            6: "#274351", 7: "#14242C", 8: "#081014",
        })
        _fallback_palette = plt.get_cmap("Blues")
        color_by_count = {
            v: _season_palette.get(v, _fallback_palette(0.35 + 0.6*i/max(1, len(counts)-1)))
            for i, v in enumerate(counts)
        }

        fig, ax = plt.subplots(figsize=(12, 12))
        india_map.plot(ax=ax, color="#f0f0f0", edgecolor="black", linewidth=0.5)
        handles = []
        for value in counts:
            sub = pts.loc[pts["Chronological_Segments"].eq(value)]
            ax.scatter(sub["long"], sub["lat"], color=[color_by_count[value]], s=65, alpha=0.9,
                       edgecolor="black", linewidths=0.3, zorder=3)
            handles.append(mpatches.Patch(color=color_by_count[value], label=f"{value} seasons (chronological segments) — {len(sub)} locations"))
        ax.legend(handles=handles, loc="lower right", fontsize=10, title="Locally identified chronological seasons", title_fontsize=12)
        ax.set_title(
            "Number of local seasons across India, 1981–2025 (Temp + Rain)\n"
            f"{baseline} seasons at {n_base}/{len(pts)} locations ({100*n_base/len(pts):.1f}%)\n"
            "Season count is derived from chronological segmentation; K-Means K is a separate diagnostic",
            fontsize=15, fontweight="bold",
        )
        ax.axis("off")
        fig.savefig(f"{OUT}/fig2_chronological_regime_segments_map.png", dpi=250, bbox_inches="tight")
        fig.savefig(f"{OUT}/fig2_season_count_map.png", dpi=250, bbox_inches="tight")
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)
        print("[Section 3] Pooled chronological segment counts:")
        print(pts["Chronological_Segments"].value_counts().sort_index().to_string())

        # Alternative map: departure from the modal national chronological-season count.
        fig, ax = plt.subplots(figsize=(12, 12))
        india_map.plot(ax=ax, color="#f0f0f0", edgecolor="black", linewidth=0.5)
        delta = pts["Chronological_Segments"].astype(float) - float(baseline)
        vmax = max(1.0, float(np.nanmax(np.abs(delta))))
        sc = ax.scatter(pts["long"], pts["lat"], c=delta, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                        s=65, edgecolors="black", linewidths=0.25, zorder=3)
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.035, pad=0.02)
        cb.set_label("Chronological seasons relative to the India-wide modal count")
        ax.set_title(f"Local chronological-season count departure from national mode ({baseline})", fontsize=15, fontweight="bold")
        ax.axis("off")
        fig.savefig(f"{OUT}/fig2_alt_chronological_segment_departure.png", dpi=250, bbox_inches="tight")
        fig.savefig(f"{OUT}/fig2_alt_season_count_vs_baseline.png", dpi=250, bbox_inches="tight")
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

        # Year-wise GIF: the same daily aggregation, k selection, adaptive window,
        # smoothing and short-fragment consolidation are recomputed for every year.
        if imageio is not None:
            gif_df = seasons_by_year.merge(locs, on="name", how="inner")
            gif_pts = gpd.GeoDataFrame(gif_df, geometry=gpd.points_from_xy(gif_df["long"], gif_df["lat"]), crs="EPSG:4326")
            gif_pts = gpd.sjoin(gif_pts, india_map, how="inner", predicate="intersects")
            finite_all = pd.to_numeric(gif_pts[year_cols].stack(), errors="coerce") if year_cols else pd.Series(dtype=float)
            finite_all = finite_all[np.isfinite(finite_all)]
            if finite_all.empty:
                print("[Section 3 GIF] No valid annual chronological-segment estimates; GIF skipped.")
            else:
                vmin, vmax = int(finite_all.min()), int(finite_all.max())
                boundaries = np.arange(vmin - 0.5, vmax + 1.5, 1.0)
                _gif_values = list(range(vmin, vmax + 1))
                _gif_colors = [
                    _season_palette.get(v, _fallback_palette(0.35 + 0.6*i/max(1, len(_gif_values)-1)))
                    for i, v in enumerate(_gif_values)
                ]
                gif_cmap = ListedColormap(_gif_colors, name="chronological_segment_count_blues")
                norm = mpl.colors.BoundaryNorm(boundaries, gif_cmap.N)
                frame_paths = []
                frames_dir = f"{OUT}/supp_chronological_segment_frames"
                os.makedirs(frames_dir, exist_ok=True)
                for year in year_cols:
                    fig, ax = plt.subplots(figsize=(10, 10))
                    india_map.plot(ax=ax, color="#f0f0f0", edgecolor="black", linewidth=0.5)
                    values = pd.to_numeric(gif_pts[year], errors="coerce")
                    valid = values.notna() & np.isfinite(values.to_numpy(float))
                    subset = gif_pts.loc[valid]
                    if subset.empty:
                        ax.text(0.5, 0.5, f"No valid chronological segment counts for {year}",
                                transform=ax.transAxes, ha="center", va="center", fontsize=14, color="dimgray")
                    else:
                        ax.scatter(subset.geometry.x, subset.geometry.y, c=values.loc[valid], cmap=gif_cmap, norm=norm,
                                   s=55, alpha=0.9, edgecolors="black", linewidths=0.2, zorder=3)
                    sm = mpl.cm.ScalarMappable(norm=norm, cmap=gif_cmap)
                    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.035, pad=0.02, ticks=list(range(vmin, vmax+1)))
                    cb.set_label("Chronological seasons (adaptive regime segments) per annual cycle")
                    ax.set_title(f"Chronological climate-regime segments across India — {year}", fontsize=16, fontweight="bold")
                    ax.axis("off")
                    frame = f"{frames_dir}/frame_{year}.png"
                    fig.savefig(frame, dpi=110, bbox_inches="tight", facecolor="white")
                    plt.close(fig)
                    frame_paths.append(frame)
                gif_path = f"{OUT}/supp_chronological_segments_per_year_{year_cols[0]}_{year_cols[-1]}.gif"
                with imageio.get_writer(gif_path, mode="I", duration=1.5, loop=0) as writer:
                    for path in frame_paths:
                        writer.append_data(imageio.imread(path))
                # Legacy filename alias retained for downstream manuscript references.
                legacy_gif = f"{OUT}/supp_seasons_per_year_{year_cols[0]}_{year_cols[-1]}.gif"
                with imageio.get_writer(legacy_gif, mode="I", duration=1.5, loop=0) as writer:
                    for path in frame_paths:
                        writer.append_data(imageio.imread(path))
                print(f"[Section 3] Saved annual chronological-segment GIF: {gif_path}")
    else:
        print("[Section 3] No location points intersect India map; maps/GIF skipped.")

r"""---
## 4. When Do Core Winter, Summer and Monsoon Arrive / Withdraw in India?

A single shared classifier is used for pooled climatologies and each annual fit. K is
selected by Kneedle; raw cluster run-length volatility determines W (15..31, odd),
W-day circular cluster-membership smoothing is applied, and fragments with duration
<=W are merged into an adjacent regime. Every final chronological segment must have
more than W days. Core winter requires matching first/last linear cluster IDs and a
uniquely lowest combined edge-segment median temperature. Core monsoon is the unique
highest-median-rainfall eligible non-winter segment with positive median rainfall and
positive annual rainfall total. The annual-max z-score is retained for diagnostics only;
it does not decide monsoon presence. Core summer is the uniquely warmest remaining
eligible segment by median daily mean temperature. Missing seasons remain NaN; there
is no calendar or fixed-k fallback.

"""

# Section 4 uses the shared Section 0 imports and helpers; no re-imports are needed.

# %%
# ==============================================================================
# SECTION 4: Pan-India Dynamically Identified Seasonal Boundaries, 1981–2025
# ==============================================================================
# Method:
#   1. Daily aggregation is daily mean air temperature + daily summed precipitation.
#   2. For pooled and each annual 365-day profile, select K in 2..8 by the shared
#      inertia-knee selector (find_shape + KneeLocator); no fixed-k fallback.
#   3. Infer W from raw circular consecutive-cluster run lengths: W=clip(4*median,
#      15,31), rounded up to odd. Smooth one-vs-rest cluster memberships circularly
#      with W; merge every segment of length <=W into an adjacent regime with the
#      greatest mean membership support. Valid segment duration is strictly >W.
#   4. Apply the one shared classifier: winter requires matching first/last IDs and
#      a uniquely lowest combined edge-segment median temperature; monsoon is the
#      unique highest-median-rain non-winter segment with positive candidate and annual
#      rainfall; summer is the uniquely highest-median-temperature remaining segment.
#   5. Annual candidate monsoon median-rainfall values form a location-specific
#      descriptive reference distribution. Its z-score is audited but never used as a
#      presence/absence gate because pooled and annual-max statistics are not comparable.
#   6. The same algorithm feeds annual boundaries, pooled maps, six-panel figures,
#      year-wise GIFs, trend tables and Table-II seasonal metrics. Pre/post values are
#      ancillary transition wetness diagnostics only, never core-season labels.


SECTION4_YEARS = list(range(1981, 2026))
SECTION4_K_RANGE = range(2, 9)
SECTION4_PROFILE_SMOOTH_DAYS = 7      # suppress isolated daily spikes before KMeans
SECTION4_MIN_VALID_DAYS = 300
SECTION4_TREND_MIN_YEARS = 15
SECTION4_TREND_BOOTSTRAP_REPS = 0  # Bootstrap confidence intervals are disabled by design.
if "TREND_BOOTSTRAP_CI" in globals():
    TREND_BOOTSTRAP_CI = False
SECTION4_MIN_CLUSTER_SIZE = 4  # only eligibility guard: every cluster must contain >=4 profile points
SECTION4_MEDIAN_DEPARTURE_RANGE = 30

SECTION4_DAILY_FEATURES = ["temperature_2m_celsius", "precipitation_mm"]
SECTION4_EVENTS = {
    "winter_start": "Winter onset",
    "winter_end": "Winter withdrawal",
    "summer_start": "Summer onset",
    "summer_end": "Summer withdrawal",
    "monsoon_start": "Monsoon onset",
    "monsoon_end": "Monsoon withdrawal",
}
# Eight-panel map/GIF order follows the supplied figure. Pre/post monsoon are
# adjacent chronological transition segments, not additional core-season labels.
SECTION4_PLOT_EVENT_SPECS = [
    ("winter_start", "Winter onset", "winter_start", "annual_winter_start"),
    ("winter_end", "Winter withdrawal", "winter_end", "annual_winter_end"),
    ("pre_monsoon_start", "Pre-monsoon onset", "pre_monsoon_start_doy", "annual_pre_monsoon_start_doy"),
    ("pre_monsoon_end", "Pre-monsoon withdrawal", "pre_monsoon_end_doy", "annual_pre_monsoon_end_doy"),
    ("monsoon_start", "Monsoon onset", "monsoon_start", "annual_monsoon_start"),
    ("monsoon_end", "Monsoon withdrawal", "monsoon_end", "annual_monsoon_end"),
    ("post_monsoon_start", "Post-monsoon onset", "post_monsoon_start_doy", "annual_post_monsoon_start_doy"),
    ("post_monsoon_end", "Post-monsoon withdrawal", "post_monsoon_end_doy", "annual_post_monsoon_end_doy"),
]
SECTION4_EVENT_SEASONS = {
    "winter_start": "winter", "winter_end": "winter",
    "summer_start": "summer", "summer_end": "summer",
    "monsoon_start": "monsoon", "monsoon_end": "monsoon",
}
SECTION4_OUTPUTS = {
    "climatology_csv": f"{OUT}/season_boundaries_pan_india_1981_2025.csv",
    "annual_csv": f"{OUT}/season_boundaries_annual_pan_india_1981_2025.csv",
    "trend_csv": f"{OUT}/season_boundary_trends_pan_india_1981_2025.csv",
    "median_facts_csv": f"{OUT}/season_boundary_median_facts_pan_india_1981_2025.csv",
    "grey_facts_csv": f"{OUT}/season_boundary_grey_circle_facts_pan_india_1981_2025.csv",
    "k_selection_csv": f"{OUT}/season_boundary_k_selection_audit_pan_india_1981_2025.csv",
    "k_selected_csv": f"{OUT}/season_boundary_k_selected_pan_india_1981_2025.csv",
    "methodology_csv": f"{OUT}/season_boundary_methodology_formulas_pan_india_1981_2025.csv",
    "table1_csv": f"{OUT}/table1_actual_core_season_boundary_dates_1981_2025.csv",
    "table2_csv": f"{OUT}/table2_regional_core_season_boundary_differences_1981_2025.csv",
    "table1_png": f"{OUT}/table1_actual_core_season_boundary_dates_1981_2025.png",
    "table2_png": f"{OUT}/table2_regional_core_season_boundary_differences_1981_2025.png",
    "transition_csv": f"{OUT}/season_transition_segments_annual_1981_2025.csv",
    "errors_csv": f"{OUT}/section4_location_analysis_errors.csv",
    "map_png": f"{OUT}/season_boundaries_pan_india_1981_2025.png",
    "legacy_map_png": f"{OUT}/winter_monsoon_boundaries_pan_india_1981_2025.png",
    "gif": f"{OUT}/supp_season_boundaries_pan_india_1981_2025.gif",
}


def _s4_daily_temp_rain(name):
    """Load a location and return daily mean temperature + daily total rain."""
    d = load_daily(name).copy()
    if "time" not in d.columns:
        if isinstance(d.index, pd.DatetimeIndex):
            index_name = d.index.name or "index"
            d = d.reset_index().rename(columns={index_name: "time"})
        else:
            raise KeyError("Section 4 expects 'time' or a DatetimeIndex.")
    missing = [c for c in SECTION4_DAILY_FEATURES if c not in d.columns]
    if missing:
        raise KeyError(f"Missing Section 4 Temp + Rain columns: {missing}")

    if pd.api.types.is_numeric_dtype(d["time"]):
        d["time"] = pd.to_datetime(d["time"], unit="s", errors="coerce")
    else:
        d["time"] = pd.to_datetime(d["time"], errors="coerce")
    d = d.dropna(subset=["time"])
    d = d.loc[d["time"].dt.year.between(SECTION4_YEARS[0], SECTION4_YEARS[-1])]
    d[SECTION4_DAILY_FEATURES] = d[SECTION4_DAILY_FEATURES].apply(pd.to_numeric, errors="coerce")
    d = d.dropna(subset=SECTION4_DAILY_FEATURES)
    if d.empty:
        return pd.DataFrame(columns=["time", *SECTION4_DAILY_FEATURES, "Year", "DOY365"])

    d = d.set_index("time").sort_index()
    daily = d.resample("D").agg({
        "temperature_2m_celsius": "mean",
        "precipitation_mm": lambda x: x.sum(min_count=1),
    }).dropna(subset=SECTION4_DAILY_FEATURES).reset_index()
    daily["Year"] = daily["time"].dt.year.astype(int)
    daily["DOY365"] = to_365_doy(daily["time"]).to_numpy()
    return daily.sort_values("time").reset_index(drop=True)


def _s4_circular_smooth(values, window):
    """Circular centered moving average; late December neighbours early January."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        return arr.copy()
    window = max(1, int(window))
    if window % 2 == 0:
        window += 1
    if window == 1:
        return arr.copy()
    pad = window // 2
    ext = np.concatenate([arr[-pad:], arr, arr[:pad]])
    return pd.Series(ext).rolling(window, center=True, min_periods=window).mean().to_numpy()[pad:pad + len(arr)]


def _s4_profile_from_daily(daily):
    """Return an interpolated 365-row profile and the observed DOY coverage."""
    cols = SECTION4_DAILY_FEATURES
    if daily is None or daily.empty:
        return None, 0
    d = daily.copy()
    if "DOY365" not in d:
        d["DOY365"] = to_365_doy(d["time"]).to_numpy()
    d = d.dropna(subset=["DOY365", *cols])
    d = d.loc[d["DOY365"].between(1, 365)].copy()
    if d.empty:
        return None, 0
    prof = d.groupby("DOY365", as_index=True)[cols].mean().reindex(range(1, 366))
    observed_doys = int(prof.dropna(subset=cols, how="any").shape[0])
    if observed_doys < SECTION4_MIN_VALID_DAYS:
        return None, observed_doys
    # Circular interpolation, including a missing run that straddles New Year.
    pad = 40
    ext = pd.concat([prof.iloc[-pad:], prof, prof.iloc[:pad]], axis=0)
    ext = ext.interpolate(method="linear", limit_direction="both")
    prof = ext.iloc[pad:pad + 365].copy()
    prof.index = pd.Index(range(1, 366), name="DOY365")
    prof = prof.replace([np.inf, -np.inf], np.nan)
    if prof[cols].isna().any().any():
        return None, observed_doys
    return prof, observed_doys


def _s4_select_optimal_k(feature_space_or_profile, max_k=8, min_cluster_size=SECTION4_MIN_CLUSTER_SIZE):
    """Select Section 4's fixed Temp+Rain profile k through the shared selector.

    The already-smoothed Temp+Rain matrix is passed directly to ``select_optimal_k``.
    Its fitted model and scaler are retained in ``DataFrame.attrs`` so the subsequent
    profile interpretation reuses the exact selected fit instead of fitting KMeans a
    second time. Section 4 has one mandated feature space, so no cross-space choice is
    performed here.
    """
    from collections.abc import Mapping
    if isinstance(feature_space_or_profile, Mapping):
        if len(feature_space_or_profile) != 1:
            raise ValueError("Section 4 uses exactly one prescribed feature space: daily mean Temp + daily total Rain.")
        space_name, value = next(iter(feature_space_or_profile.items()))
    else:
        space_name, value = "daily_mean_temperature + daily_total_rainfall", feature_space_or_profile

    if isinstance(value, pd.DataFrame):
        if all(col in value.columns for col in SECTION4_DAILY_FEATURES):
            raw = value[SECTION4_DAILY_FEATURES].to_numpy(dtype=float)
        else:
            raw = value.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    else:
        raw = np.asarray(value, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 2 or raw.shape[0] < 3 or not np.isfinite(raw).all():
        raise ValueError("Section 4 k selection expects a finite 365-row Temp+Rain matrix.")

    smoothed = np.column_stack([
        _s4_circular_smooth(raw[:, j], SECTION4_PROFILE_SMOOTH_DAYS)
        for j in range(raw.shape[1])
    ])
    selection = select_optimal_k(
        smoothed,
        k_values=range(2, min(int(max_k), 8) + 1),
        min_cluster_size=int(min_cluster_size),
        min_cluster_size_floor=int(min_cluster_size),
        min_cluster_fraction=0.0,
        scale=True,
        random_state=42,
        n_init=10,
        max_iter=300,
    )
    audit = selection["diagnostics"].copy()
    if "min_cluster_size_required" in audit.columns:
        audit = audit.rename(columns={"min_cluster_size_required": "required_min_cluster_n"})
    # Keep both size columns in the audit schema. The location summary below
    # reads these exact names; omitting smallest_cluster_pct caused every Section 4
    # location to fall into the exception handler after completing all annual fits.
    audit["smallest_cluster_pct"] = (
        100.0 * pd.to_numeric(audit["smallest_cluster_n"], errors="coerce") / float(len(raw))
    )
    audit["required_min_cluster_pct"] = 100.0 * int(min_cluster_size) / float(len(raw))
    audit["feature_space"] = str(space_name)  # fixed model input; not a selected/competing space
    audit["selected_k"] = audit["k"].eq(selection["selected_k"]) if selection["selected_k"] is not None else False
    audit["decision"] = np.where(audit["selected_k"], "SELECTED_INERTIA_KNEE",
                                 np.where(audit["eligible_cluster_size"], "ELIGIBLE_NOT_SELECTED", "FAIL_MIN_CLUSTER_SIZE_GUARD"))
    audit["selected_k_by_knee"] = audit["selected_k"].astype(bool)
    audit["knee_status"] = np.where(audit["selected_k"], "selected", audit.get("knee_status", "not_selected"))
    audit.attrs["selected_model"] = selection.get("model")
    audit.attrs["selected_scaler"] = selection.get("scaler")
    audit.attrs["selected_X_scaled"] = selection.get("X_scaled")
    audit.attrs["selection_status"] = selection.get("status")
    audit.attrs["selection_message"] = selection.get("message")
    return selection.get("selected_k"), audit


def _s4_fit_profile(profile, selected_k, selected_model=None, selected_scaler=None):
    """Fit/reuse KMeans and apply the single shared volatility-adaptive segmentation."""
    result = {"status": "profile_not_fitted", "k": selected_k, "labels": None,
              "means": pd.DataFrame(), "segments": [], "events": {}, "ids": {},
              "profile": profile, "dynamic_window_days": np.nan,
              "chronological_segment_count": np.nan}
    if profile is None or len(profile) != 365 or selected_k is None:
        return result
    k = int(selected_k)
    if k < 2 or k > 8 or k >= len(profile):
        result["status"] = "invalid_selected_k"
        return result
    features = SECTION4_DAILY_FEATURES
    x_sm = np.column_stack([
        _s4_circular_smooth(profile[features[0]].to_numpy(float), SECTION4_PROFILE_SMOOTH_DAYS),
        _s4_circular_smooth(profile[features[1]].to_numpy(float), SECTION4_PROFILE_SMOOTH_DAYS),
    ])
    try:
        if selected_model is not None and getattr(selected_model, "n_clusters", None) == k:
            model = selected_model
            if selected_scaler is None:
                raise ValueError("Selected scaler missing for the supplied fitted KMeans model.")
            scaler = selected_scaler
            raw_labels = np.asarray(model.labels_, dtype=int)
            if raw_labels.size != len(profile):
                raw_labels = model.predict(scaler.transform(x_sm)).astype(int)
        else:
            scaler = StandardScaler()
            X = scaler.fit_transform(x_sm)
            model = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
            raw_labels = model.fit_predict(X).astype(int)
    except Exception as exc:
        result["status"] = f"kmeans_error:{type(exc).__name__}:{exc}"
        return result

    temp = profile[features[0]].to_numpy(float)
    rain = profile[features[1]].to_numpy(float)
    try:
        segmentation = _s3_adaptive_segment_labels(raw_labels, temp, rain)
    except Exception as exc:
        result["status"] = f"adaptive_segmentation_error:{type(exc).__name__}:{exc}"
        return result
    means_rows = []
    for cid in sorted(np.unique(raw_labels)):
        mask = raw_labels == cid
        means_rows.append({
            "cluster_id": int(cid), "n_doys": int(mask.sum()),
            "mean_temp_c": float(np.mean(temp[mask])),
            "median_temp_c": float(np.median(temp[mask])),
            "mean_rain_mm_day": float(np.mean(rain[mask])),
            "median_rain_mm_day": float(np.median(rain[mask])),
            "sum_rain_mm_per_climatological_year": float(np.sum(rain[mask])),
        })
    means = pd.DataFrame(means_rows).set_index("cluster_id")
    result.update({
        "status": "segmented", "k": k, "actual_cluster_count": int(len(means)),
        "labels": segmentation["labels"], "raw_labels": raw_labels,
        "means": means, "model": model, "scaler": scaler,
        "segments": segmentation["segments"],
        "segmentation": segmentation,
        "dynamic_window_days": int(segmentation["dynamic_window_days"]),
        "minimum_valid_segment_days_exclusive": int(segmentation["minimum_valid_segment_days_exclusive"]),
        "chronological_segment_count": int(segmentation["chronological_segment_count"]),
        "raw_cluster_run_lengths": segmentation["raw_run_lengths"],
        "merge_iterations": int(segmentation["merge_iterations"]),
    })
    return result


def _s4_identify_core_seasons(profile, fit, rainfall_baseline=None):
    """Shared circular segment-role classifier for core winter, monsoon and summer.

    The first and last linear DOY runs are first tested together as one circular
    edge segment. If that segment is uniquely coldest, it is winter and its two
    calendar-edge boundaries are reported separately. If it is NOT winter, it is
    still treated as one circular chronological segment when competing for monsoon
    or summer; it is never double-counted as two independent candidates.

    Monsoon is the uniquely highest-median-rainfall eligible non-winter segment.
    It is accepted only when its median daily rainfall and the observed annual rainfall
    total are positive. The former z-score gate is deliberately not used for presence/
    absence: it compared a pooled climatological candidate against the distribution of
    annual maxima, which are not like-for-like statistics. That z-score is retained as
    an audit diagnostic only. Summer is the uniquely highest-median-temperature
    segment remaining after accepted winter and monsoon segments are removed. All
    failed roles remain unidentified; no calendar fallback is used.
    """
    events = {key: np.nan for key in SECTION4_EVENTS}
    linear_segments = list(fit.get("segments", [])) if fit else []
    if not linear_segments or profile is None:
        return {
            "events": events,
            "identified": {"winter": False, "summer": False, "monsoon": False},
            "reason": {"winter": "no_valid_segments", "summer": "no_valid_segments", "monsoon": "no_valid_segments"},
            "candidate_monsoon": None, "diagnostics": {}, "season_segment_stats": {},
            "transitions": {"pre_monsoon": {}, "post_monsoon": {}},
            "status": "0_of_3_core_seasons_identified",
        }

    temp = profile[SECTION4_DAILY_FEATURES[0]].to_numpy(float)
    rain = profile[SECTION4_DAILY_FEATURES[1]].to_numpy(float)
    W = int(fit.get("dynamic_window_days", 15))
    first, last = linear_segments[0], linear_segments[-1]
    edge_ids_match = len(linear_segments) > 1 and int(first["cluster_id"]) == int(last["cluster_id"])

    def _values_for_segment(segment, key, fallback_array):
        observed_key = "observed_daily_temp_values" if key == "temp" else "observed_daily_rain_values"
        observed = np.asarray(segment.get(observed_key, []), dtype=float)
        observed = observed[np.isfinite(observed)]
        if observed.size:
            return observed
        indices = np.asarray(segment.get("indices", []), dtype=int)
        values = np.asarray(fallback_array, dtype=float)[indices]
        return values[np.isfinite(values)]

    def _segment_stats(segment, *, start=None, end=None, indices=None, edge_parts=None):
        if edge_parts is not None:
            temp_parts = [_values_for_segment(part, "temp", temp) for part in edge_parts]
            rain_parts = [_values_for_segment(part, "rain", rain) for part in edge_parts]
            tv = np.concatenate([x for x in temp_parts if x.size]) if any(x.size for x in temp_parts) else np.asarray([], dtype=float)
            rv = np.concatenate([x for x in rain_parts if x.size]) if any(x.size for x in rain_parts) else np.asarray([], dtype=float)
            duration = int(sum(int(part["duration_days"]) for part in edge_parts))
        else:
            tv = _values_for_segment(segment, "temp", temp)
            rv = _values_for_segment(segment, "rain", rain)
            duration = int(segment["duration_days"])
        if tv.size == 0 and indices is not None:
            tv = temp[np.asarray(indices, dtype=int)]
        if rv.size == 0 and indices is not None:
            rv = rain[np.asarray(indices, dtype=int)]
        result = {
            "cluster_id": int(segment["cluster_id"]),
            "start_doy": int(start if start is not None else segment["start_doy"]),
            "end_doy": int(end if end is not None else segment["end_doy"]),
            "duration_days": duration,
            "median_daily_temp_c": float(np.median(tv)) if tv.size else float(segment.get("median_daily_temp_c", np.nan)),
            "mean_daily_temp_c": float(np.mean(tv)) if tv.size else float(segment.get("mean_daily_temp_c", np.nan)),
            "median_daily_rain_mm": float(np.median(rv)) if rv.size else float(segment.get("median_daily_rain_mm", np.nan)),
            "mean_daily_rain_mm": float(np.mean(rv)) if rv.size else float(segment.get("mean_daily_rain_mm", np.nan)),
            "total_rain_mm": float(np.sum(rv)) if rv.size else float(segment.get("total_rain_mm", np.nan)),
        }
        return result

    # Circular sequence used for role selection and adjacent transition lookup.
    # If first/last IDs match, combine them into one segment ordered last -> first.
    if edge_ids_match:
        edge_segment = _segment_stats(
            first, start=last["start_doy"], end=first["end_doy"],
            indices=np.r_[first["indices"], last["indices"]], edge_parts=(first, last),
        )
        middle_segments = [_segment_stats(seg) for seg in linear_segments[1:-1]]
        circular_segments = [edge_segment] + middle_segments
    else:
        circular_segments = [_segment_stats(seg) for seg in linear_segments]
        edge_segment = None

    winter_ok = False
    winter_median_temp = np.nan
    winter_stats = None
    winter_circular_index = None
    if edge_ids_match and len(circular_segments) > 1:
        winter_median_temp = float(edge_segment["median_daily_temp_c"])
        competing_temp_medians = [float(seg["median_daily_temp_c"]) for seg in circular_segments[1:]]
        winter_ok = bool(
            competing_temp_medians
            and np.isfinite(winter_median_temp)
            and all(winter_median_temp < value and not np.isclose(winter_median_temp, value)
                    for value in competing_temp_medians)
        )
        if winter_ok:
            winter_stats = dict(edge_segment)
            winter_stats["start_doy"] = int(last["start_doy"])
            winter_stats["end_doy"] = int(first["end_doy"])
            winter_circular_index = 0
            events["winter_start"] = float(last["start_doy"])
            events["winter_end"] = float(first["end_doy"])

    # The same circular edge segment is excluded only when it passes the winter test.
    nonwinter_indices = [i for i in range(len(circular_segments)) if not (winter_ok and i == 0)]
    monsoon_candidates = [i for i in nonwinter_indices if circular_segments[i]["duration_days"] > W]
    candidate_monsoon_max_median = (
        float(max(circular_segments[i]["median_daily_rain_mm"] for i in monsoon_candidates))
        if monsoon_candidates else np.nan
    )
    candidate_monsoon_idx = None
    candidate_monsoon = None
    monsoon_candidate_selection_reason = "no_eligible_nonwinter_segment"
    if monsoon_candidates:
        highest_median_rain = candidate_monsoon_max_median
        highest_rain_matches = [
            i for i in monsoon_candidates
            if np.isclose(float(circular_segments[i]["median_daily_rain_mm"]), highest_median_rain,
                          rtol=1e-9, atol=1e-10)
        ]
        if len(highest_rain_matches) == 1:
            candidate_monsoon_idx = highest_rain_matches[0]
            monsoon_candidate_selection_reason = "unique_highest_median_daily_rainfall"
            candidate_monsoon = dict(circular_segments[candidate_monsoon_idx])
            candidate_monsoon["segment_index"] = int(candidate_monsoon_idx)
        else:
            monsoon_candidate_selection_reason = "highest_median_daily_rainfall_not_unique"

    baseline = rainfall_baseline or {}
    annual_rain_total = float(baseline.get("annual_rain_total_mm", np.sum(rain)))
    baseline_mean = float(baseline.get("mean", np.nan))
    baseline_std = float(baseline.get("std", np.nan))
    baseline_n = int(baseline.get("n", 0) or 0)

    candidate_rate = float(candidate_monsoon["median_daily_rain_mm"]) if candidate_monsoon else np.nan
    candidate_mean_rate = float(candidate_monsoon["mean_daily_rain_mm"]) if candidate_monsoon else np.nan
    candidate_z = np.nan
    if (candidate_monsoon is not None and baseline_n >= 2
            and np.isfinite(baseline_mean) and np.isfinite(baseline_std)
            and baseline_std > 0 and np.isfinite(candidate_rate)):
        # Retain the old z-score for diagnosis only. It is NOT an acceptance gate.
        candidate_z = float((candidate_rate - baseline_mean) / baseline_std)

    eligible_rain_medians = sorted(
        [float(circular_segments[i]["median_daily_rain_mm"]) for i in monsoon_candidates
         if np.isfinite(circular_segments[i]["median_daily_rain_mm"])],
        reverse=True,
    )
    runner_up_median = eligible_rain_medians[1] if len(eligible_rain_medians) > 1 else np.nan
    rainfall_gap = candidate_rate - runner_up_median if np.isfinite(candidate_rate) and np.isfinite(runner_up_median) else np.nan
    rainfall_ratio = (
        candidate_rate / runner_up_median
        if np.isfinite(candidate_rate) and np.isfinite(runner_up_median) and runner_up_median > 0
        else np.nan
    )
    candidate_duration_fraction = (
        float(candidate_monsoon["duration_days"]) / 365.0 if candidate_monsoon else np.nan
    )

    monsoon_ok = False
    monsoon_reason = monsoon_candidate_selection_reason
    if candidate_monsoon is not None:
        if not np.isfinite(annual_rain_total) or annual_rain_total <= 0:
            monsoon_reason = "zero_or_invalid_annual_rainfall"
        elif not np.isfinite(candidate_rate) or candidate_rate <= 0:
            monsoon_reason = "unique_wettest_segment_has_zero_or_invalid_median_rainfall"
        else:
            monsoon_ok = True
            monsoon_reason = "identified_unique_highest_median_rainfall_positive_total_no_zscore_gate"

    monsoon_idx = candidate_monsoon_idx if monsoon_ok else None
    if monsoon_ok and candidate_monsoon is not None:
        events["monsoon_start"] = float(candidate_monsoon["start_doy"])
        events["monsoon_end"] = float(candidate_monsoon["end_doy"])

    remaining_indices = [i for i in nonwinter_indices if monsoon_idx is None or i != monsoon_idx]
    summer_idx = None
    summer_ok = False
    summer_reason = "no_eligible_nonwinter_nonmonsoon_segment"
    summer_candidates = [i for i in remaining_indices if circular_segments[i]["duration_days"] > W]
    if summer_candidates:
        sorted_by_temp = sorted(
            summer_candidates,
            key=lambda i: float(circular_segments[i]["median_daily_temp_c"]),
            reverse=True,
        )
        top = sorted_by_temp[0]
        top_temp = float(circular_segments[top]["median_daily_temp_c"])
        tied = [
            i for i in sorted_by_temp[1:]
            if np.isclose(float(circular_segments[i]["median_daily_temp_c"]), top_temp,
                          rtol=1e-9, atol=1e-8)
        ]
        if tied:
            summer_reason = "highest_median_temperature_not_unique"
        else:
            summer_idx = top
            summer_ok = True
            summer_reason = "identified"
            events["summer_start"] = float(circular_segments[top]["start_doy"])
            events["summer_end"] = float(circular_segments[top]["end_doy"])

    season_segment_stats = {}
    if winter_ok and winter_stats is not None:
        season_segment_stats["winter"] = winter_stats
    if monsoon_ok and monsoon_idx is not None:
        season_segment_stats["monsoon"] = dict(circular_segments[monsoon_idx])
    if summer_ok and summer_idx is not None:
        season_segment_stats["summer"] = dict(circular_segments[summer_idx])

    # Immediate pre/post-monsoon segments are retained as chronological transitions.
    # They appear in separate transition panels/tables but are never counted as core seasons.
    transitions = {"pre_monsoon": {}, "post_monsoon": {}}
    if monsoon_ok and monsoon_idx is not None:
        mrate = float(circular_segments[monsoon_idx]["mean_daily_rain_mm"])
        for phase, idx in (
            ("pre_monsoon", (monsoon_idx - 1) % len(circular_segments)),
            ("post_monsoon", (monsoon_idx + 1) % len(circular_segments)),
        ):
            if (winter_ok and idx == winter_circular_index) or idx == summer_idx or idx == monsoon_idx:
                transitions[phase] = {"exists": False, "classification": "not_identified_as_distinct_transition"}
                continue
            seg = circular_segments[idx]
            rate = float(seg["mean_daily_rain_mm"])
            ratio = rate / mrate if mrate > 0 else np.nan
            if not np.isfinite(ratio):
                wet = "unknown"
            elif ratio <= 0.25:
                wet = "relatively_dry"
            elif ratio >= 0.50:
                wet = "relatively_wet"
            else:
                wet = "intermediate"
            transitions[phase] = {
                "exists": True, "classification": wet, "relative_wetness": wet,
                "cluster_id": int(seg["cluster_id"]), "start_doy": int(seg["start_doy"]),
                "end_doy": int(seg["end_doy"]), "duration_days": int(seg["duration_days"]),
                "mean_temp_c": float(seg["mean_daily_temp_c"]), "mean_rain_mm_day": rate,
                "rain_total_mm": float(seg["total_rain_mm"]),
                "precip_rate_ratio_to_monsoon": float(ratio) if np.isfinite(ratio) else np.nan,
                "annual_precip_share_pct": 100.0 * float(seg["total_rain_mm"]) / annual_rain_total
                    if np.isfinite(annual_rain_total) and annual_rain_total > 0 else np.nan,
            }

    winter_reason = "identified" if winter_ok else (
        "first_last_cluster_ids_do_not_match" if not edge_ids_match
        else "combined_edge_segment_median_temperature_not_uniquely_lowest"
    )
    reasons = {"winter": winter_reason, "monsoon": monsoon_reason, "summer": summer_reason}
    ids = {
        "winter": int(winter_stats["cluster_id"]) if winter_ok and winter_stats else None,
        "monsoon": int(circular_segments[monsoon_idx]["cluster_id"]) if monsoon_ok and monsoon_idx is not None else None,
        "summer": int(circular_segments[summer_idx]["cluster_id"]) if summer_ok and summer_idx is not None else None,
        "pre_monsoon": transitions["pre_monsoon"].get("cluster_id"),
        "post_monsoon": transitions["post_monsoon"].get("cluster_id"),
    }
    identified_count = int(winter_ok) + int(monsoon_ok) + int(summer_ok)
    diagnostics = {
        "winter_combined_edge_median_temp_c": winter_median_temp,
        "annual_rain_total_mm": annual_rain_total,
        "monsoon_candidate_median_daily_rain_mm": candidate_rate,
        "monsoon_candidate_max_median_daily_rain_mm": candidate_monsoon_max_median,
        "monsoon_candidate_mean_daily_rain_mm": candidate_monsoon.get("mean_daily_rain_mm", np.nan) if candidate_monsoon else np.nan,
        "monsoon_candidate_total_rain_mm": candidate_monsoon.get("total_rain_mm", np.nan) if candidate_monsoon else np.nan,
        "monsoon_candidate_duration_days": candidate_monsoon.get("duration_days", np.nan) if candidate_monsoon else np.nan,
        "monsoon_candidate_zscore_diagnostic_only": candidate_z,
        "monsoon_candidate_runner_up_median_daily_rain_mm": runner_up_median,
        "monsoon_candidate_rainfall_gap_vs_runner_up_mm_day": rainfall_gap,
        "monsoon_candidate_rainfall_ratio_vs_runner_up": rainfall_ratio,
        "monsoon_candidate_duration_fraction_of_365d": candidate_duration_fraction,
        "monsoon_zscore_gate_applied": False,
        "monsoon_reference_mean_45y": baseline_mean,
        "monsoon_reference_std_45y": baseline_std,
        "monsoon_reference_n_45y": baseline_n,
        "monsoon_identification_reason": monsoon_reason,
        "winter_identification_reason": winter_reason,
        "summer_identification_reason": summer_reason,
        "winter_identified": bool(winter_ok),
        "summer_identified": bool(summer_ok),
        "monsoon_identified": bool(monsoon_ok),
        "n_core_seasons_identified": identified_count,
        "chronological_segment_count": int(fit.get("chronological_segment_count", len(linear_segments))),
        "dynamic_window_days": W,
    }
    return {
        "events": events,
        "identified": {"winter": winter_ok, "summer": summer_ok, "monsoon": monsoon_ok},
        "reason": reasons, "ids": ids, "diagnostics": diagnostics,
        "candidate_monsoon": candidate_monsoon,
        "candidate_monsoon_max_median_daily_rain_mm": candidate_monsoon_max_median,
        "selected_monsoon_segment_index": monsoon_idx,
        "selected_summer_segment_index": summer_idx,
        "winter_segment_indices": [0, len(linear_segments) - 1] if winter_ok else [],
        "season_segment_stats": season_segment_stats,
        "transitions": transitions,
        "status": f"{identified_count}_of_3_core_seasons_identified",
    }


def _s4_attach_core_roles(profile, fit, rainfall_baseline=None):
    """Attach the shared core-season decisions and exact segment statistics to a fit."""
    roles = _s4_identify_core_seasons(profile, fit, rainfall_baseline=rainfall_baseline)
    fit = dict(fit)
    fit.update({
        "events": roles["events"], "roles": roles,
        "identified": roles["identified"], "identification_reason": roles["reason"],
        "ids": roles["ids"], "diagnostics": roles["diagnostics"],
        "shoulder_wetdry": roles["transitions"], "intervals": {},
        "status": roles["status"],
    })
    for season in ("winter", "summer", "monsoon"):
        stats = roles.get("season_segment_stats", {}).get(season)
        fit["intervals"][season] = None
        if stats is not None and np.isfinite(roles["events"].get(f"{season}_start", np.nan)):
            fit["intervals"][season] = {
                "start": float(stats["start_doy"]), "end": float(stats["end_doy"]),
                "duration_days": int(stats["duration_days"]),
                "median_temp_c": float(stats["median_daily_temp_c"]),
                "mean_rain_mm_day": float(stats["mean_daily_rain_mm"]),
                "rain_total_mm": float(stats["total_rain_mm"]),
            }
    return fit

def _s4_circular_median(values):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    if not len(values):
        return np.nan
    angle = 2 * np.pi * (values - 1.0) / 365.0
    z = np.exp(1j * angle).mean()
    ref = float(np.angle(z) * 365.0 / (2.0 * np.pi) + 1.0) if abs(z) > 1e-10 else float(values[0])
    delta = (values - ref + 182.5) % 365.0 - 182.5
    return float((ref + np.median(delta) - 1.0) % 365.0 + 1.0)


def _s4_wrap_diff(value, reference):
    if not np.isfinite(value) or not np.isfinite(reference):
        return np.nan
    return float((float(value) - float(reference) + 182.5) % 365.0 - 182.5)


def _s4_doy_label(value):
    if not np.isfinite(value):
        return "Not identified"
    doy = (int(round(value)) - 1) % 365 + 1
    return (pd.Timestamp("2023-01-01") + pd.Timedelta(days=doy - 1)).strftime("%d %b")


def _s4_actual_date_label(year, doy365):
    """Convert the retained literal DOY (1..365) to a date without leap-day shifting."""
    try:
        year = int(year)
        doy365 = int(round(float(doy365)))
        if not 1 <= doy365 <= 365:
            return "Not identified"
        date = pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=doy365 - 1)
        return date.strftime("%Y-%m-%d") if date.year == year else "Not identified"
    except (TypeError, ValueError, OverflowError):
        return "Not identified"


def _s4_seasonal_weather_metrics(year_daily, events):
    """Calculate annual season mean daily temperature and total rainfall.

    Each season uses the inclusive circular interval from its data-derived onset to
    withdrawal on the retained 365-day index. Leap years keep Feb 29 at literal DOY 60
    and do not shift March dates. Only leap-year DOY 366 (Dec 31) is excluded so the
    profile has at most 365 samples; no February/March day is removed or merged.

    Formulas for a season's selected daily observations D:
        mean temperature = sum(T_d for d in D) / number of observed T_d
        seasonal total rain = sum(P_d for d in D), in mm per season
        mean daily rain = seasonal total rain / number of observed P_d
    If a core-season boundary is not identified, its quantities remain NaN. The
    classifier has already enforced the strict volatility-adaptive duration rule.
    """
    seasons = ("winter", "summer", "monsoon")
    out = {}
    if year_daily is None or year_daily.empty:
        d = pd.DataFrame()
    else:
        d = year_daily.copy()
        d["time"] = pd.to_datetime(d["time"], errors="coerce")
        if "DOY365" not in d.columns:
            d["DOY365"] = to_365_doy(d["time"]).to_numpy()
        doy = pd.to_numeric(d["DOY365"], errors="coerce")
        d["_weather_doy365"] = doy
        # Exclude only leap-year DOY 366 (Dec 31); retain Feb 29 and all dates
        # through Dec 30 with their literal day-of-year indices.
        d = d.loc[d["_weather_doy365"].between(1, 365)].copy()
        d["_temp"] = pd.to_numeric(d["temperature_2m_celsius"], errors="coerce")
        d["_rain"] = pd.to_numeric(d["precipitation_mm"], errors="coerce")

    for season in seasons:
        start = events.get(f"{season}_start", np.nan) if events else np.nan
        end = events.get(f"{season}_end", np.nan) if events else np.nan
        out[f"annual_{season}_mean_daily_temp_c"] = np.nan
        out[f"annual_{season}_total_rain_mm"] = np.nan
        out[f"annual_{season}_mean_daily_rain_mm"] = np.nan
        out[f"annual_{season}_n_days"] = 0
        if d.empty or not (np.isfinite(start) and np.isfinite(end)):
            continue
        numeric_doy = pd.to_numeric(d["_weather_doy365"], errors="coerce").to_numpy(float)
        mask = circular_phase_mask(start, end, numeric_doy)
        season_d = d.loc[mask].copy()
        if season_d.empty:
            continue
        temp = pd.to_numeric(season_d["_temp"], errors="coerce").to_numpy(float)
        rain = pd.to_numeric(season_d["_rain"], errors="coerce").to_numpy(float)
        valid_temp = np.isfinite(temp)
        valid_rain = np.isfinite(rain)
        out[f"annual_{season}_n_days"] = int(max(valid_temp.sum(), valid_rain.sum()))
        if int(valid_temp.sum()) > 0:
            out[f"annual_{season}_mean_daily_temp_c"] = float(np.mean(temp[valid_temp]))
        if int(valid_rain.sum()) > 0:
            total = float(np.sum(rain[valid_rain]))
            out[f"annual_{season}_total_rain_mm"] = total
            out[f"annual_{season}_mean_daily_rain_mm"] = total / int(valid_rain.sum())
    return out


def _s4_add_wetdry_summary(annual_df):
    """Summarize ancillary pre/post-monsoon transition wetness diagnostics.

    These adjacent intervals are not core seasons; their labels are descriptive only.
    This helper does not reclassify the three core seasons or run a separate test.
    """
    rows = []
    for name, group in annual_df.groupby("name", sort=False):
        out = {"name": name}
        for phase in ("pre_monsoon", "post_monsoon"):
            class_col = f"annual_{phase}_wetdry_class"
            ratio_col = f"annual_{phase}_rain_rate_ratio_to_monsoon"
            labels = group[class_col].astype("string") if class_col in group else pd.Series(dtype="string")
            valid = labels[~labels.isna() & ~labels.isin(["not_identified", "not_identified_as_distinct_season", "unknown"])]
            counts = valid.value_counts()
            out[f"{phase}_wetdry_class_mode"] = str(counts.index[0]) if len(counts) else "not_identified"
            out[f"{phase}_wetdry_n_years_classified"] = int(len(valid))
            out[f"{phase}_wetdry_n_relatively_dry_years"] = int(counts.get("relatively_dry", 0))
            out[f"{phase}_wetdry_n_intermediate_years"] = int(counts.get("intermediate", 0))
            out[f"{phase}_wetdry_n_relatively_wet_years"] = int(counts.get("relatively_wet", 0))
            out[f"{phase}_wetdry_fraction_relatively_dry"] = float(counts.get("relatively_dry", 0) / len(valid)) if len(valid) else np.nan
            out[f"{phase}_wetdry_fraction_intermediate"] = float(counts.get("intermediate", 0) / len(valid)) if len(valid) else np.nan
            out[f"{phase}_wetdry_fraction_relatively_wet"] = float(counts.get("relatively_wet", 0) / len(valid)) if len(valid) else np.nan
            ratio = pd.to_numeric(group.get(ratio_col, pd.Series(np.nan, index=group.index)), errors="coerce")
            out[f"{phase}_rain_rate_ratio_mean_to_monsoon"] = float(ratio.mean()) if ratio.notna().any() else np.nan
            out[f"{phase}_rain_rate_ratio_median_to_monsoon"] = float(ratio.median()) if ratio.notna().any() else np.nan
        rows.append(out)
    return pd.DataFrame(rows)


def _s4_pvalue(value):
    """Parse numeric or formatted p-values, including strings such as '<1e-20'."""
    if value is None or pd.isna(value):
        return np.nan
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return np.nan
        if value.startswith("<"):
            try:
                upper_bound = float(value[1:].strip())
                # A reported bound such as '<0.05' establishes strict p<0.05.
                # Use the next representable float below that bound; do not invent
                # an arbitrary half-bound estimate (which could misclassify '<0.08').
                return float(np.nextafter(upper_bound, -np.inf))
            except ValueError:
                return np.nan
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return np.nan


def _s4_joint_gate(mmk_p, tfpw_p, alpha=0.05):
    """A trend is confirmed only when both required p-values are finite and < alpha."""
    a, b = _s4_pvalue(mmk_p), _s4_pvalue(tfpw_p)
    return bool(np.isfinite(a) and np.isfinite(b) and a < alpha and b < alpha)


def _s4_trend_one(values, years):
    """Circular boundary trend: original Sen slope is reported only after the joint gate."""
    arr = pd.DataFrame({
        "year": pd.to_numeric(pd.Series(years), errors="coerce"),
        "doy": pd.to_numeric(pd.Series(values), errors="coerce"),
    }).dropna().sort_values("year").drop_duplicates("year")
    n = int(len(arr))
    result = {
        "n_years": n,
        "sen_slope_days_per_decade": np.nan,
        "mmk_p_value": np.nan, "mmk_significant": False,
        "tfpw_mk_p_value": np.nan, "tfpw_mk_significant": False,
        "joint_significant": False, "trend_direction": "not_confirmed",
        "trend_status": "insufficient_years", "trend_diagnostics_warnings": "",
    }
    if n < SECTION4_TREND_MIN_YEARS:
        return result

    reference = _s4_circular_median(arr["doy"])
    y_unwrapped = reference + np.asarray([_s4_wrap_diff(v, reference) for v in arr["doy"]], dtype=float)
    year_values = arr["year"].to_numpy(dtype=float)
    equally_spaced = bool(n >= 2 and np.all(np.diff(year_values) == 1))
    try:
        if "analyze_trends" not in globals() or not callable(analyze_trends):
            raise NameError("The shared Section 0 analyze_trends() function is not available")
        diag = analyze_trends(
            y_unwrapped, time=year_values, alpha=0.05, bootstrap_reps=0,
            random_state=42, require_regular_spacing=equally_spaced,
        )
        raw_slope = float(diag.estimates.loc["sen_slope_original", "estimate"]) * 10.0
        tests = diag.tests
        mmk = tests.loc["Modified Mann-Kendall (Hamed-Rao)"] if "Modified Mann-Kendall (Hamed-Rao)" in tests.index else None
        tfpw = tests.loc["Trend-free pre-whitening MK (TFPW-MK)"] if "Trend-free pre-whitening MK (TFPW-MK)" in tests.index else None
        mmk_p = _s4_pvalue(mmk.get("p_value")) if mmk is not None and equally_spaced else np.nan
        tfpw_p = _s4_pvalue(tfpw.get("p_value")) if tfpw is not None and equally_spaced else np.nan
        joint = _s4_joint_gate(mmk_p, tfpw_p)
        result.update({
            "mmk_p_value": mmk_p,
            "mmk_significant": bool(np.isfinite(mmk_p) and mmk_p < 0.05),
            "tfpw_mk_p_value": tfpw_p,
            "tfpw_mk_significant": bool(np.isfinite(tfpw_p) and tfpw_p < 0.05),
            "joint_significant": joint,
            "sen_slope_days_per_decade": round(raw_slope, 3) if joint else np.nan,
            "trend_direction": ("delaying" if raw_slope > 0 else "advancing" if raw_slope < 0 else "no net displacement") if joint else "not_confirmed",
            "trend_status": ("confirmed_both_MMK_and_TFPW_p_lt_0.05" if joint else
                             "not_confirmed_both_tests_not_below_0.05" if equally_spaced else
                             "tests_suppressed_missing_years"),
            "trend_diagnostics_warnings": " | ".join(getattr(diag, "warnings", []) or []),
        })
    except Exception as exc:
        result["trend_status"] = f"shared_analyze_trends_failed:{type(exc).__name__}:{exc}"
    return result


def _s4_trend_numeric_one(values, years):
    """Non-circular annual metric trend with the same strict MMK AND TFPW-MK gate."""
    arr = pd.DataFrame({
        "year": pd.to_numeric(pd.Series(years), errors="coerce"),
        "value": pd.to_numeric(pd.Series(values), errors="coerce"),
    }).dropna().sort_values("year").drop_duplicates("year")
    n = int(len(arr))
    result = {
        "n_years": n, "sen_slope_per_decade": np.nan,
        "mmk_p_value": np.nan, "mmk_significant": False,
        "tfpw_mk_p_value": np.nan, "tfpw_mk_significant": False,
        "joint_significant": False, "trend_direction": "not_confirmed",
        "trend_status": "insufficient_years", "trend_diagnostics_warnings": "",
    }
    if n < SECTION4_TREND_MIN_YEARS:
        return result
    year_values = arr["year"].to_numpy(dtype=float)
    equally_spaced = bool(n >= 2 and np.all(np.diff(year_values) == 1))
    try:
        if "analyze_trends" not in globals() or not callable(analyze_trends):
            raise NameError("The shared Section 0 analyze_trends() function is not available")
        diag = analyze_trends(
            arr["value"].to_numpy(float), time=year_values, alpha=0.05,
            bootstrap_reps=0, random_state=42, require_regular_spacing=equally_spaced,
        )
        raw_slope = float(diag.estimates.loc["sen_slope_original", "estimate"]) * 10.0
        tests = diag.tests
        mmk = tests.loc["Modified Mann-Kendall (Hamed-Rao)"] if "Modified Mann-Kendall (Hamed-Rao)" in tests.index else None
        tfpw = tests.loc["Trend-free pre-whitening MK (TFPW-MK)"] if "Trend-free pre-whitening MK (TFPW-MK)" in tests.index else None
        mmk_p = _s4_pvalue(mmk.get("p_value")) if mmk is not None and equally_spaced else np.nan
        tfpw_p = _s4_pvalue(tfpw.get("p_value")) if tfpw is not None and equally_spaced else np.nan
        joint = _s4_joint_gate(mmk_p, tfpw_p)
        result.update({
            "mmk_p_value": mmk_p,
            "mmk_significant": bool(np.isfinite(mmk_p) and mmk_p < 0.05),
            "tfpw_mk_p_value": tfpw_p,
            "tfpw_mk_significant": bool(np.isfinite(tfpw_p) and tfpw_p < 0.05),
            "joint_significant": joint,
            "sen_slope_per_decade": round(raw_slope, 3) if joint else np.nan,
            "trend_direction": ("increasing" if raw_slope > 0 else "decreasing" if raw_slope < 0 else "no net change") if joint else "not_confirmed",
            "trend_status": ("confirmed_both_MMK_and_TFPW_p_lt_0.05" if joint else
                             "not_confirmed_both_tests_not_below_0.05" if equally_spaced else
                             "tests_suppressed_missing_years"),
            "trend_diagnostics_warnings": " | ".join(getattr(diag, "warnings", []) or []),
        })
    except Exception as exc:
        result["trend_status"] = f"shared_analyze_trends_failed:{type(exc).__name__}:{exc}"
    return result


def _s4_region(lat, lon):
    """The same coordinate-box regional grouping used in the supplied grey-circle notebook."""
    if pd.isna(lat) or pd.isna(lon):
        return "Unknown"
    if lat >= 29.5:
        return "Himalaya / far north (>=29.5N)"
    if lat < 21.5:
        return "South peninsula (<21.5N)"
    if lon >= 89.75:
        return "North-east (>=89.75E)"
    if lon >= 87:
        return "West Bengal, Bihar & Sikkim (87-89.75E)"
    return "Other"


def _s4_draw_anomaly_map(ax, gdf, event, title, median_doy, values, colorbar=False):
    """Notebook-style map: blue earlier, red later than the fixed all-India median."""
    india_map.plot(ax=ax, color="#f0f0f0", edgecolor="black", linewidth=0.45, zorder=1)
    vals = np.asarray(values, dtype=float)
    good = np.isfinite(vals)
    anomalies = np.full(len(vals), np.nan, dtype=float)
    if np.isfinite(median_doy):
        anomalies[good] = [_s4_wrap_diff(v, median_doy) for v in vals[good]]
    if good.any():
        sc = ax.scatter(gdf.loc[good, "long"], gdf.loc[good, "lat"], c=anomalies[good],
                        cmap=DIVERGENT_CMAP if "DIVERGENT_CMAP" in globals() else "RdBu_r",
                        vmin=-SECTION4_MEDIAN_DEPARTURE_RANGE, vmax=SECTION4_MEDIAN_DEPARTURE_RANGE,
                        s=23, edgecolor="black", linewidths=0.15, zorder=3)
    else:
        cmap = DIVERGENT_CMAP if "DIVERGENT_CMAP" in globals() else "RdBu_r"
        sc = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-SECTION4_MEDIAN_DEPARTURE_RANGE,
                                                             SECTION4_MEDIAN_DEPARTURE_RANGE), cmap=cmap)
        sc.set_array([])
    missing = ~good
    if missing.any():
        ax.scatter(gdf.loc[missing, "long"], gdf.loc[missing, "lat"], s=24, facecolor="none",
                   edgecolor="grey", linewidths=0.65, zorder=4)
    median_label = _s4_doy_label(median_doy)
    count = int(good.sum())
    ax.set_title(f"{title}\nIndia median: {median_label} | identified {count}/{len(gdf)}",
                 fontsize=10.5, fontweight="bold")
    ax.set_xlim(66, 98.5)
    ax.set_ylim(6, 37.5)
    ax.axis("off")
    return sc, anomalies



def _s4_refresh_annual_segment_statistics(fit, year_daily):
    """Replace interpolated annual segment statistics with observed daily values.

    The 365-day profile may interpolate a limited number of missing DOY bins for
    model fitting. Seasonal-role medians and the annual candidate-rainfall totals,
    however, are recomputed from observed daily aggregates wherever available.
    """
    fit = dict(fit)
    refreshed = []
    if year_daily is None or year_daily.empty:
        return fit
    daily = year_daily.copy()
    if "DOY365" not in daily.columns:
        daily["DOY365"] = to_365_doy(daily["time"]).to_numpy()
    daily = daily.loc[pd.to_numeric(daily["DOY365"], errors="coerce").between(1, 365)].copy()
    daily["_temp_obs"] = pd.to_numeric(daily["temperature_2m_celsius"], errors="coerce")
    daily["_rain_obs"] = pd.to_numeric(daily["precipitation_mm"], errors="coerce")
    for original in fit.get("segments", []):
        seg = dict(original)
        mask = circular_phase_mask(seg["start_doy"], seg["end_doy"],
                                   pd.to_numeric(daily["DOY365"], errors="coerce").to_numpy(float))
        part = daily.loc[mask]
        tv = part["_temp_obs"].dropna().to_numpy(float)
        rv = part["_rain_obs"].dropna().to_numpy(float)
        # Keep the raw observations in memory for the combined winter-edge median.
        seg["observed_daily_temp_values"] = tv
        seg["observed_daily_rain_values"] = rv
        seg["observed_n_temp_days"] = int(tv.size)
        seg["observed_n_rain_days"] = int(rv.size)
        if tv.size:
            seg["median_daily_temp_c"] = float(np.median(tv))
            seg["mean_daily_temp_c"] = float(np.mean(tv))
        if rv.size:
            seg["median_daily_rain_mm"] = float(np.median(rv))
            seg["mean_daily_rain_mm"] = float(np.mean(rv))
            seg["total_rain_mm"] = float(np.sum(rv))
        refreshed.append(seg)
    fit["segments"] = refreshed
    return fit

def _s4_analyse_location(rec):
    """Pooled climatology + annual fits with one location-specific 45-year rain baseline."""
    name = str(rec["name"])
    try:
        daily = _s4_daily_temp_rain(name)
        if daily.empty:
            raise ValueError("No valid daily Temp + Rain observations")
        full_profile, full_profile_days = _s4_profile_from_daily(daily)
        if full_profile is None:
            raise ValueError(f"Full-period profile has only {full_profile_days} valid DOYs")

        k_all, pooled_k_audit = _s4_select_optimal_k(
            {"daily_mean_temperature + daily_total_rainfall": full_profile[SECTION4_DAILY_FEATURES]},
            max_k=8, min_cluster_size=SECTION4_MIN_CLUSTER_SIZE)
        if k_all is None:
            raise ValueError("No defensible pooled inertia knee among eligible k=2..8 solutions")
        pooled_model = pooled_k_audit.attrs.get("selected_model")
        pooled_scaler = pooled_k_audit.attrs.get("selected_scaler")
        pooled_k_audit.insert(0, "name", name)
        pooled_k_audit.insert(1, "fit_period", "pooled_1981_2025")
        pooled_raw_fit = _s4_fit_profile(full_profile, k_all, pooled_model, pooled_scaler)
        if pooled_raw_fit.get("labels") is None:
            raise ValueError(f"Pooled adaptive segmentation failed: {pooled_raw_fit.get('status')}")

        # First pass: create each annual fit and retain the maximum median daily-rainfall
        # rate across eligible non-winter segments. The resulting 45-year distribution
        # is retained as a diagnostic only; it does not determine monsoon presence.
        annual_fit_cache = {}
        k_selection_rows = [pooled_k_audit]
        candidate_rates = []
        for year in SECTION4_YEARS:
            yd = daily.loc[daily["Year"].eq(year)].copy()
            n_valid = int(yd["DOY365"].nunique())
            year_profile, profile_days = (None, n_valid)
            year_k_audit = pd.DataFrame()
            year_fit = None
            k_year = None
            if n_valid >= SECTION4_MIN_VALID_DAYS:
                year_profile, profile_days = _s4_profile_from_daily(yd)
                if year_profile is not None:
                    k_year, year_k_audit = _s4_select_optimal_k(
                        {"daily_mean_temperature + daily_total_rainfall": year_profile[SECTION4_DAILY_FEATURES]},
                        max_k=8, min_cluster_size=SECTION4_MIN_CLUSTER_SIZE)
                    year_model = year_k_audit.attrs.get("selected_model")
                    year_scaler = year_k_audit.attrs.get("selected_scaler")
                    if not year_k_audit.empty:
                        year_k_audit.insert(0, "name", name)
                        year_k_audit.insert(1, "fit_period", f"year_{year}")
                        year_k_audit["year"] = int(year)
                        k_selection_rows.append(year_k_audit)
                    if k_year is not None:
                        year_fit = _s4_fit_profile(year_profile, k_year, year_model, year_scaler)
                        if year_fit is not None and year_fit.get("labels") is not None:
                            year_fit = _s4_refresh_annual_segment_statistics(year_fit, yd)
            preliminary = None
            if year_fit is not None and year_fit.get("labels") is not None:
                annual_total_observed = float(pd.to_numeric(yd["precipitation_mm"], errors="coerce").sum(min_count=1))
                preliminary = _s4_identify_core_seasons(
                    year_profile, year_fit,
                    rainfall_baseline={"annual_rain_total_mm": annual_total_observed},
                )
                annual_candidate_max = preliminary.get("diagnostics", {}).get(
                    "monsoon_candidate_max_median_daily_rain_mm", np.nan
                )
                if np.isfinite(annual_candidate_max):
                    candidate_rates.append(float(annual_candidate_max))
            annual_fit_cache[int(year)] = {
                "daily": yd, "profile": year_profile, "n_valid": n_valid,
                "profile_days": profile_days, "k": k_year, "fit": year_fit,
                "k_audit": year_k_audit, "preliminary_roles": preliminary,
            }

        baseline_n = int(len(candidate_rates))
        baseline_mean = float(np.mean(candidate_rates)) if baseline_n else np.nan
        baseline_std = float(np.std(candidate_rates, ddof=1)) if baseline_n > 1 else np.nan
        rainfall_baseline = {"mean": baseline_mean, "std": baseline_std, "n": baseline_n}
        # Annual candidate distribution is retained for auditing only. It is not a
        # pooled-vs-annual acceptance gate; the pooled and annual segment candidates
        # are classified from their own chronological segment rainfall ordering.
        pooled_fit = _s4_attach_core_roles(full_profile, pooled_raw_fit, rainfall_baseline)
        pooled_roles = pooled_fit["roles"]

        summary = {
            "name": name,
            "k_selected_1981_2025": int(pooled_fit["k"]),
            "feature_space_1981_2025": str(pooled_k_audit.loc[pooled_k_audit["selected_k"], "feature_space"].iloc[0]),
            "k_selection_smallest_cluster_n_1981_2025": int(pooled_k_audit.loc[pooled_k_audit["selected_k"], "smallest_cluster_n"].iloc[0]),
            "k_selection_smallest_cluster_pct_1981_2025": float(pooled_k_audit.loc[pooled_k_audit["selected_k"], "smallest_cluster_pct"].iloc[0]),
            "k_selection_required_min_cluster_n_1981_2025": int(pooled_k_audit.loc[pooled_k_audit["selected_k"], "required_min_cluster_n"].iloc[0]),
            "k_selection_required_min_cluster_pct_1981_2025": float(pooled_k_audit.loc[pooled_k_audit["selected_k"], "required_min_cluster_pct"].iloc[0]),
            "actual_clusters_1981_2025": int(pooled_fit["actual_cluster_count"]),
            "chronological_segments_1981_2025": int(pooled_fit["chronological_segment_count"]),
            "dynamic_window_days_1981_2025": int(pooled_fit["dynamic_window_days"]),
            "minimum_valid_segment_duration_days_exclusive_1981_2025": int(pooled_fit["dynamic_window_days"]),
            "full_profile_valid_doys": int(full_profile_days),
            "winter_cluster_id": pooled_roles["ids"].get("winter"),
            "summer_cluster_id": pooled_roles["ids"].get("summer"),
            "monsoon_cluster_id": pooled_roles["ids"].get("monsoon"),
            "winter_identified": bool(pooled_roles["identified"]["winter"]),
            "summer_identified": bool(pooled_roles["identified"]["summer"]),
            "monsoon_identified": bool(pooled_roles["identified"]["monsoon"]),
            "n_core_seasons_identified": int(pooled_roles["diagnostics"]["n_core_seasons_identified"]),
            "winter_identification_reason": pooled_roles["reason"]["winter"],
            "summer_identification_reason": pooled_roles["reason"]["summer"],
            "monsoon_identification_reason": pooled_roles["reason"]["monsoon"],
            "no_separate_dry_summer": not bool(pooled_roles["identified"]["summer"]),
            "winter_monsoon_same_cluster": bool(pooled_roles["ids"].get("winter") is not None and pooled_roles["ids"].get("winter") == pooled_roles["ids"].get("monsoon")),
            "monsoon_candidate_median_daily_rain_mm": pooled_roles["diagnostics"].get("monsoon_candidate_median_daily_rain_mm", np.nan),
            "monsoon_candidate_max_median_daily_rain_mm": pooled_roles["diagnostics"].get("monsoon_candidate_max_median_daily_rain_mm", np.nan),
            "monsoon_candidate_total_rain_mm": pooled_roles["diagnostics"].get("monsoon_candidate_total_rain_mm", np.nan),
            "monsoon_candidate_duration_days": pooled_roles["diagnostics"].get("monsoon_candidate_duration_days", np.nan),
            "monsoon_candidate_zscore_diagnostic_only": pooled_roles["diagnostics"].get("monsoon_candidate_zscore_diagnostic_only", np.nan),
            "monsoon_candidate_runner_up_median_daily_rain_mm": pooled_roles["diagnostics"].get("monsoon_candidate_runner_up_median_daily_rain_mm", np.nan),
            "monsoon_candidate_rainfall_gap_vs_runner_up_mm_day": pooled_roles["diagnostics"].get("monsoon_candidate_rainfall_gap_vs_runner_up_mm_day", np.nan),
            "monsoon_candidate_rainfall_ratio_vs_runner_up": pooled_roles["diagnostics"].get("monsoon_candidate_rainfall_ratio_vs_runner_up", np.nan),
            "monsoon_candidate_duration_fraction_of_365d": pooled_roles["diagnostics"].get("monsoon_candidate_duration_fraction_of_365d", np.nan),
            "monsoon_zscore_gate_applied": False,
            "monsoon_reference_mean_45y": baseline_mean,
            "monsoon_reference_std_45y": baseline_std,
            "monsoon_reference_n_45y": baseline_n,
            "annual_rain_total_climatology_mm": pooled_roles["diagnostics"].get("annual_rain_total_mm", np.nan),
            "status": pooled_roles["status"],
        }
        for event in SECTION4_EVENTS:
            summary[event] = pooled_roles["events"].get(event, np.nan)
            summary[f"{event}_date"] = _s4_doy_label(summary[event])
        # Intervening segments are retained as transitions, not reclassified as core seasons.
        for phase in ("pre_monsoon", "post_monsoon"):
            detail = pooled_roles.get("transitions", {}).get(phase, {}) or {}
            summary[f"{phase}_start_doy"] = detail.get("start_doy", np.nan) if detail.get("exists", False) else np.nan
            summary[f"{phase}_end_doy"] = detail.get("end_doy", np.nan) if detail.get("exists", False) else np.nan
            summary[f"{phase}_duration_days"] = detail.get("duration_days", np.nan) if detail.get("exists", False) else np.nan
            summary[f"{phase}_wetdry_class"] = detail.get("classification", "not_identified_as_distinct_transition")
            summary[f"{phase}_start_date"] = _s4_doy_label(summary[f"{phase}_start_doy"])
            summary[f"{phase}_end_date"] = _s4_doy_label(summary[f"{phase}_end_doy"])

        annual_rows = []
        for year in SECTION4_YEARS:
            cache = annual_fit_cache[int(year)]
            yd, profile, k_year, year_fit = cache["daily"], cache["profile"], cache["k"], cache["fit"]
            n_valid, profile_days, year_k_audit = cache["n_valid"], cache["profile_days"], cache["k_audit"]
            if year_fit is not None and year_fit.get("labels") is not None and profile is not None:
                annual_rain_total_observed = float(pd.to_numeric(yd["precipitation_mm"], errors="coerce").sum(min_count=1))
                annual_baseline = {**rainfall_baseline, "annual_rain_total_mm": annual_rain_total_observed}
                final_fit = _s4_attach_core_roles(profile, year_fit, annual_baseline)
                roles = final_fit["roles"]
                events = roles["events"]
                seasonal_weather = _s4_seasonal_weather_metrics(yd, events)
                transitions = roles["transitions"]
                monsoon_interval = final_fit.get("intervals", {}).get("monsoon")
                monsoon_rate = float(monsoon_interval["mean_rain_mm_day"]) if monsoon_interval else np.nan
                phase_rain = {}
                for phase in ("pre_monsoon", "post_monsoon"):
                    detail = transitions.get(phase, {}) or {}
                    rate = pd.to_numeric(pd.Series([detail.get("mean_rain_mm_day", np.nan)]), errors="coerce").iloc[0]
                    ratio = pd.to_numeric(pd.Series([detail.get("precip_rate_ratio_to_monsoon", np.nan)]), errors="coerce").iloc[0]
                    phase_rain[f"annual_{phase}_rain_mm_day"] = float(rate) if np.isfinite(rate) else np.nan
                    phase_rain[f"annual_{phase}_monsoon_reference_rain_mm_day"] = monsoon_rate
                    phase_rain[f"annual_{phase}_rain_rate_difference_mm_day"] = float(rate - monsoon_rate) if np.isfinite(rate) and np.isfinite(monsoon_rate) else np.nan
                    phase_rain[f"annual_{phase}_rain_rate_ratio_to_monsoon"] = float(ratio) if np.isfinite(ratio) else np.nan
                    phase_rain[f"annual_{phase}_wetdry_class"] = detail.get("classification", "not_identified_as_distinct_season")
                    phase_rain[f"annual_{phase}_wetdry_exists"] = bool(detail.get("exists", False))
                selected_k_row = year_k_audit.loc[year_k_audit["selected_k"]] if not year_k_audit.empty and "selected_k" in year_k_audit else pd.DataFrame()
                selected_k_row = selected_k_row.iloc[0] if not selected_k_row.empty else {}
                diag = roles["diagnostics"]
                row = {
                    "name": name, "year": int(year),
                    "k_selected_1981_2025": int(pooled_fit["k"]),
                    "k_selected_year": int(final_fit["k"]),
                    "feature_space_year": str(selected_k_row.get("feature_space", "daily_mean_temperature + daily_total_rainfall")),
                    "k_selection_smallest_cluster_n_year": float(selected_k_row.get("smallest_cluster_n", np.nan)),
                    "k_selection_smallest_cluster_pct_year": float(selected_k_row.get("smallest_cluster_pct", np.nan)),
                    "k_selection_required_min_cluster_n_year": float(selected_k_row.get("required_min_cluster_n", np.nan)),
                    "k_selection_required_min_cluster_pct_year": float(selected_k_row.get("required_min_cluster_pct", np.nan)),
                    "actual_clusters_year": int(final_fit["actual_cluster_count"]),
                    "chronological_segments_year": int(final_fit["chronological_segment_count"]),
                    "dynamic_window_days_year": int(final_fit["dynamic_window_days"]),
                    "minimum_valid_segment_duration_days_exclusive_year": int(final_fit["dynamic_window_days"]),
                    "valid_days": n_valid, "valid_doys": int(profile_days),
                    "annual_fit_status": roles["status"],
                    "winter_identified": bool(roles["identified"]["winter"]),
                    "summer_identified": bool(roles["identified"]["summer"]),
                    "monsoon_identified": bool(roles["identified"]["monsoon"]),
                    "winter_identification_reason": roles["reason"]["winter"],
                    "summer_identification_reason": roles["reason"]["summer"],
                    "monsoon_identification_reason": roles["reason"]["monsoon"],
                    "winter_cluster_id_year": roles["ids"].get("winter"),
                    "summer_cluster_id_year": roles["ids"].get("summer"),
                    "monsoon_cluster_id_year": roles["ids"].get("monsoon"),
                    "annual_rain_total_mm": diag.get("annual_rain_total_mm", np.nan),
                    "monsoon_candidate_median_daily_rain_mm": diag.get("monsoon_candidate_median_daily_rain_mm", np.nan),
                    "monsoon_candidate_max_median_daily_rain_mm": diag.get("monsoon_candidate_max_median_daily_rain_mm", np.nan),
                    "monsoon_candidate_mean_daily_rain_mm": diag.get("monsoon_candidate_mean_daily_rain_mm", np.nan),
                    "monsoon_candidate_total_rain_mm": diag.get("monsoon_candidate_total_rain_mm", np.nan),
                    "monsoon_candidate_duration_days": diag.get("monsoon_candidate_duration_days", np.nan),
                    "monsoon_candidate_zscore_diagnostic_only": diag.get("monsoon_candidate_zscore_diagnostic_only", np.nan),
                    "monsoon_candidate_runner_up_median_daily_rain_mm": diag.get("monsoon_candidate_runner_up_median_daily_rain_mm", np.nan),
                    "monsoon_candidate_rainfall_gap_vs_runner_up_mm_day": diag.get("monsoon_candidate_rainfall_gap_vs_runner_up_mm_day", np.nan),
                    "monsoon_candidate_rainfall_ratio_vs_runner_up": diag.get("monsoon_candidate_rainfall_ratio_vs_runner_up", np.nan),
                    "monsoon_candidate_duration_fraction_of_365d": diag.get("monsoon_candidate_duration_fraction_of_365d", np.nan),
                    "monsoon_zscore_gate_applied": False,
                    "monsoon_reference_mean_45y": baseline_mean,
                    "monsoon_reference_std_45y": baseline_std,
                    "monsoon_reference_n_45y": baseline_n,
                    **{f"annual_{event}": events.get(event, np.nan) for event in SECTION4_EVENTS},
                    **{f"annual_{event}_date": _s4_actual_date_label(year, events.get(event, np.nan)) for event in SECTION4_EVENTS},
                    **{f"annual_{phase}_start_doy": (transitions.get(phase, {}) or {}).get("start_doy", np.nan) if (transitions.get(phase, {}) or {}).get("exists", False) else np.nan for phase in ("pre_monsoon", "post_monsoon")},
                    **{f"annual_{phase}_end_doy": (transitions.get(phase, {}) or {}).get("end_doy", np.nan) if (transitions.get(phase, {}) or {}).get("exists", False) else np.nan for phase in ("pre_monsoon", "post_monsoon")},
                    **{f"annual_{phase}_duration_days": (transitions.get(phase, {}) or {}).get("duration_days", np.nan) if (transitions.get(phase, {}) or {}).get("exists", False) else np.nan for phase in ("pre_monsoon", "post_monsoon")},
                    **phase_rain,
                    **seasonal_weather,
                }
            else:
                row = {
                    "name": name, "year": int(year),
                    "k_selected_1981_2025": int(pooled_fit["k"]),
                    "k_selected_year": k_year if k_year is not None else np.nan,
                    "valid_days": n_valid, "valid_doys": profile_days,
                    "annual_fit_status": "insufficient_data_or_profile_fit_failed",
                    "chronological_segments_year": np.nan, "dynamic_window_days_year": np.nan,
                    "winter_identified": False, "summer_identified": False, "monsoon_identified": False,
                    "winter_identification_reason": "annual_profile_or_k_fit_failed",
                    "summer_identification_reason": "annual_profile_or_k_fit_failed",
                    "monsoon_identification_reason": "annual_profile_or_k_fit_failed",
                    "annual_rain_total_mm": float(yd["precipitation_mm"].sum()) if not yd.empty else np.nan,
                    "monsoon_candidate_median_daily_rain_mm": np.nan,
                    "monsoon_candidate_max_median_daily_rain_mm": np.nan,
                    "monsoon_candidate_total_rain_mm": np.nan,
                    "monsoon_candidate_zscore_diagnostic_only": np.nan,
                    "monsoon_candidate_runner_up_median_daily_rain_mm": np.nan,
                    "monsoon_candidate_rainfall_gap_vs_runner_up_mm_day": np.nan,
                    "monsoon_candidate_rainfall_ratio_vs_runner_up": np.nan,
                    "monsoon_candidate_duration_fraction_of_365d": np.nan,
                    "monsoon_zscore_gate_applied": False,
                    "monsoon_reference_mean_45y": baseline_mean,
                    "monsoon_reference_std_45y": baseline_std,
                    "monsoon_reference_n_45y": baseline_n,
                    **{f"annual_{event}": np.nan for event in SECTION4_EVENTS},
                    **{f"annual_{event}_date": "Not identified" for event in SECTION4_EVENTS},
                    **{f"annual_{phase}_start_doy": np.nan for phase in ("pre_monsoon", "post_monsoon")},
                    **{f"annual_{phase}_end_doy": np.nan for phase in ("pre_monsoon", "post_monsoon")},
                    **{f"annual_{phase}_duration_days": np.nan for phase in ("pre_monsoon", "post_monsoon")},
                    **{f"annual_{phase}_rain_mm_day": np.nan for phase in ("pre_monsoon", "post_monsoon")},
                    **{f"annual_{phase}_monsoon_reference_rain_mm_day": np.nan for phase in ("pre_monsoon", "post_monsoon")},
                    **{f"annual_{phase}_rain_rate_difference_mm_day": np.nan for phase in ("pre_monsoon", "post_monsoon")},
                    **{f"annual_{phase}_rain_rate_ratio_to_monsoon": np.nan for phase in ("pre_monsoon", "post_monsoon")},
                    **{f"annual_{phase}_wetdry_class": "not_identified_as_distinct_season" for phase in ("pre_monsoon", "post_monsoon")},
                    **{f"annual_{phase}_wetdry_exists": False for phase in ("pre_monsoon", "post_monsoon")},
                    **_s4_seasonal_weather_metrics(yd, {}),
                }
            annual_rows.append(row)

        return {"summary": summary, "annual_rows": annual_rows, "k_selection_rows": k_selection_rows}
    except Exception as exc:
        status = f"analysis_error:{type(exc).__name__}:{exc}"
        _trace = traceback.format_exc()
        summary = {
            "name": name, "status": status, "analysis_error": f"{type(exc).__name__}: {exc}",
            "analysis_traceback": _trace, "k_selected_1981_2025": np.nan,
            "feature_space_1981_2025": "not_available",
            "k_selection_smallest_cluster_n_1981_2025": np.nan,
            "k_selection_smallest_cluster_pct_1981_2025": np.nan,
            "k_selection_required_min_cluster_n_1981_2025": np.nan,
            "k_selection_required_min_cluster_pct_1981_2025": np.nan,
            "actual_clusters_1981_2025": np.nan, "chronological_segments_1981_2025": np.nan,
            "dynamic_window_days_1981_2025": np.nan,
            "minimum_valid_segment_duration_days_exclusive_1981_2025": np.nan,
            "full_profile_valid_doys": np.nan, "winter_identified": False,
            "summer_identified": False, "monsoon_identified": False,
            "n_core_seasons_identified": 0,
            "winter_identification_reason": "analysis_error",
            "summer_identification_reason": "analysis_error",
            "monsoon_identification_reason": "analysis_error",
            "no_separate_dry_summer": True, "winter_monsoon_same_cluster": False,
            "monsoon_candidate_median_daily_rain_mm": np.nan,
            "monsoon_candidate_max_median_daily_rain_mm": np.nan,
            "monsoon_candidate_total_rain_mm": np.nan,
            "monsoon_candidate_duration_days": np.nan,
            "monsoon_candidate_zscore_diagnostic_only": np.nan,
            "monsoon_reference_mean_45y": np.nan, "monsoon_reference_std_45y": np.nan,
            "monsoon_reference_n_45y": 0, "annual_rain_total_climatology_mm": np.nan,
        }
        for event in SECTION4_EVENTS:
            summary[event] = np.nan
            summary[f"{event}_date"] = "Not identified"
        for phase in ("pre_monsoon", "post_monsoon"):
            summary[f"{phase}_start_doy"] = np.nan
            summary[f"{phase}_end_doy"] = np.nan
            summary[f"{phase}_duration_days"] = np.nan
            summary[f"{phase}_wetdry_class"] = "analysis_error"
            summary[f"{phase}_start_date"] = "Not identified"
            summary[f"{phase}_end_date"] = "Not identified"
        annual_rows = []
        for year in SECTION4_YEARS:
            row = {
                "name": name, "year": int(year), "annual_fit_status": status,
                "analysis_error": f"{type(exc).__name__}: {exc}", "analysis_traceback": _trace,
                "k_selected_1981_2025": np.nan, "k_selected_year": np.nan,
                "chronological_segments_year": np.nan, "dynamic_window_days_year": np.nan,
                "valid_days": 0, "valid_doys": 0,
                "winter_identified": False, "summer_identified": False, "monsoon_identified": False,
                "winter_identification_reason": "analysis_error",
                "summer_identification_reason": "analysis_error",
                "monsoon_identification_reason": "analysis_error",
                "annual_rain_total_mm": np.nan,
                "monsoon_candidate_median_daily_rain_mm": np.nan,
                "monsoon_candidate_max_median_daily_rain_mm": np.nan,
                "monsoon_candidate_mean_daily_rain_mm": np.nan,
                "monsoon_candidate_total_rain_mm": np.nan,
                "monsoon_candidate_duration_days": np.nan,
                "monsoon_candidate_zscore_diagnostic_only": np.nan,
                "monsoon_reference_mean_45y": np.nan,
                "monsoon_reference_std_45y": np.nan,
                "monsoon_reference_n_45y": 0,
            }
            for event in SECTION4_EVENTS:
                row[f"annual_{event}"] = np.nan
                row[f"annual_{event}_date"] = "Not identified"
            for phase in ("pre_monsoon", "post_monsoon"):
                row[f"annual_{phase}_start_doy"] = np.nan
                row[f"annual_{phase}_end_doy"] = np.nan
                row[f"annual_{phase}_duration_days"] = np.nan
                row[f"annual_{phase}_rain_mm_day"] = np.nan
                row[f"annual_{phase}_monsoon_reference_rain_mm_day"] = np.nan
                row[f"annual_{phase}_rain_rate_difference_mm_day"] = np.nan
                row[f"annual_{phase}_rain_rate_ratio_to_monsoon"] = np.nan
                row[f"annual_{phase}_wetdry_class"] = "analysis_error"
                row[f"annual_{phase}_wetdry_exists"] = False
            for season in ("winter", "summer", "monsoon"):
                row[f"annual_{season}_mean_daily_temp_c"] = np.nan
                row[f"annual_{season}_total_rain_mm"] = np.nan
                row[f"annual_{season}_mean_daily_rain_mm"] = np.nan
                row[f"annual_{season}_n_days"] = 0
            annual_rows.append(row)
        return {"summary": summary, "annual_rows": annual_rows, "k_selection_rows": []}

def _s4_trends_for_location(name, group):
    """One-row-per-location diagnostics for boundary dates and seasonal climate metrics."""
    out = {"name": name}
    group = group.sort_values("year")
    # Boundary DOY series are circularly unwrapped by _s4_trend_one before the shared
    # trend_diagnostics.analyze_trends engine is called.
    for event in SECTION4_EVENTS:
        tr = _s4_trend_one(group[f"annual_{event}"], group["year"])
        for key, value in tr.items():
            out[f"{event}_{key}"] = value

    # Mean of annual seasonal values provides a per-location 1981-2025 summary; all
    # trend inference still runs through the same common analyze_trends function.
    for season in ("winter", "summer", "monsoon"):
        for metric, output_prefix, display in [
            (f"annual_{season}_mean_daily_temp_c", f"{season}_mean_daily_temp_c", "mean daily temperature"),
            (f"annual_{season}_total_rain_mm", f"{season}_total_rain_mm_per_season", "seasonal rainfall total"),
        ]:
            values = pd.to_numeric(group[metric], errors="coerce")
            out[f"{output_prefix}_mean_1981_2025"] = float(values.mean()) if values.notna().any() else np.nan
            out[f"{output_prefix}_median_1981_2025"] = float(values.median()) if values.notna().any() else np.nan
            out[f"{output_prefix}_n_years"] = int(values.notna().sum())
            tr = _s4_trend_numeric_one(values, group["year"])
            for key, value in tr.items():
                out[f"{output_prefix}_{key}"] = value
    return out

def _s4_build_trend_tables(annual_df):
    """Parallel one-row-per-location trend summary for all six annual core-season boundaries."""
    tasks = [(str(name), group.copy()) for name, group in annual_df.groupby("name", sort=False)]
    if not tasks:
        return pd.DataFrame(columns=["name"])
    n_jobs = int(N_JOBS) if "N_JOBS" in globals() else 1
    return pd.DataFrame(Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_s4_trends_for_location)(name, group) for name, group in tasks
    ))


def _s4_median_fact_tables(climatology, annual, locations):
    """Create notebook-style event and region counts for departures from India's median."""
    needed = [c for c in ["name", "lat", "long"] if c in locations.columns]
    loc = locations[needed].drop_duplicates("name")
    d = climatology.copy()
    missing_geo = [c for c in ["lat", "long"] if c not in d.columns]
    if missing_geo:
        geo = loc[["name", *missing_geo]]
        d = d.merge(geo, on="name", how="left", validate="one_to_one")
    d["region"] = [_s4_region(a, o) for a, o in zip(d["lat"], d["long"])]
    facts = []
    for event, label in SECTION4_EVENTS.items():
        vals = pd.to_numeric(d[event], errors="coerce")
        median = _s4_circular_median(vals)
        delta = np.asarray([_s4_wrap_diff(v, median) if np.isfinite(v) and np.isfinite(median) else np.nan for v in vals], dtype=float)
        d[f"{event}_india_median_doy"] = median
        d[f"{event}_india_median_date"] = _s4_doy_label(median)
        d[f"{event}_days_vs_india_median"] = delta
        d[f"{event}_outside_30d_median_band"] = np.abs(delta) > SECTION4_MEDIAN_DEPARTURE_RANGE
        for region, g in d.groupby("region", dropna=False):
            dg = pd.to_numeric(g[f"{event}_days_vs_india_median"], errors="coerce").dropna()
            facts.append({
                "event": event, "event_label": label, "region": region,
                "india_median_doy": median, "india_median_date": _s4_doy_label(median),
                "n_locations_total": int(len(g)), "n_identified": int(dg.size),
                "n_earlier_than_median": int((dg < 0).sum()),
                "n_later_than_median": int((dg > 0).sum()),
                "n_equal_to_median": int((dg == 0).sum()),
                "n_more_than_30_days_from_median": int((dg.abs() > SECTION4_MEDIAN_DEPARTURE_RANGE).sum()),
                "n_not_identified": int(len(g) - dg.size),
            })
    d["region"] = d["region"].astype(str)
    grey_cols = [c for c in ["name", "lat", "long", "region", "k_selected_1981_2025",
                              "no_separate_dry_summer", "winter_monsoon_same_cluster",
                              "pre_monsoon_wetdry_class_mode",
                              "post_monsoon_wetdry_class_mode",
                              "pre_monsoon_wetdry_class", "post_monsoon_wetdry_class",
                              "pre_monsoon_exists_wetdry", "post_monsoon_exists_wetdry",
                              "pre_monsoon_rain_rate_ratio_to_monsoon", "post_monsoon_rain_rate_ratio_to_monsoon"] if c in d.columns]
    for event in SECTION4_EVENTS:
        grey_cols.extend([c for c in [event, f"{event}_date", f"{event}_india_median_date",
                                       f"{event}_days_vs_india_median", f"{event}_outside_30d_median_band"] if c in d.columns])
    return pd.DataFrame(facts), d[grey_cols].copy()




# ==============================================================================
# TABLE II: annual and 10-year step=1 temperature/rainfall window diagnostics
# ==============================================================================
TABLE2_METRIC_FORMULAS = [
    ("annual_daily_temp_avg_c", "1 yr (no overlap); 10 yr (step=1)",
     "For each year y, Tbar_y=(1/365)*sum_{d=1}^{365} T[d,y]. For each 10-year window W, value=mean_y_in_W(Tbar_y)."),
    ("annual_daily_temp_min_c", "10 yr (step=1)",
     "For each year y, Tmin_y=min_{d=1,...,365} T[d,y]. For each 10-year window W, value=(1/NY)*sum_{y in W} Tmin_y."),
    ("annual_daily_temp_max_c", "10 yr (step=1)",
     "For each year y, Tmax_y=max_{d=1,...,365} T[d,y]. For each 10-year window W, value=(1/NY)*sum_{y in W} Tmax_y."),
    ("annual_rain_total_avg_mm", "10 yr (step=1)",
     "For each year y, Rtotal_y=sum_{d=1}^{365} R[d,y]. For each 10-year window W, value=(1/NY)*sum_{y in W} Rtotal_y."),
    ("annual_daily_rain_avg_mm_day", "10 yr (step=1)",
     "For each year y, Rbar_y=(1/365)*sum_{d=1}^{365} R[d,y]. For each 10-year window W, value=(1/NY)*sum_{y in W} Rbar_y."),
    ("monsoon_daily_rain_avg_mm_day", "10 yr (step=1)",
     "For each year y, Rmonsoon_mean_y=(1/NM_y)*sum_{d in SM_y} R[d,y], where SM_y is the dynamically identified monsoon set and NM_y=|SM_y|. Window value=mean_y(Rmonsoon_mean_y)."),
    ("summer_daily_temp_max_c", "10 yr (step=1)",
     "For each year y, Tmax_summer_y=max(T[d,y] over the dynamically identified core-summer interval); each 10-year window reports the maximum of these annual summer maxima."),
    ("summer_daily_temp_min_c", "10 yr (step=1)",
     "For each year y, Tmin_summer_y=min(T[d,y] over the dynamically identified core-summer interval); each 10-year window reports the minimum of these annual summer minima."),
    ("summer_seasonal_rain_total_avg_mm", "10 yr (step=1)",
     "For each year y, Rsummer_y=sum(P[d,y] over the dynamically identified core-summer interval); each 10-year window reports the mean of identified annual summer totals."),
    ("monsoon_seasonal_rain_total_avg_mm", "10 yr (step=1)",
     "For each year y, Rmonsoon_y=sum_{d in SM_y} R[d,y]. Window value=(1/NY)*sum_{y in W} Rmonsoon_y."),
    ("monsoon_seasonal_rain_total_max_mm", "10 yr (step=1)",
     "For each year y, Rmonsoon_y=sum_{d in SM_y} R[d,y]. Window value=max_{y in W}(Rmonsoon_y), the wettest monsoon in the window."),
    ("monsoon_seasonal_rain_total_min_mm", "10 yr (step=1)",
     "For each year y, Rmonsoon_y=sum_{d in SM_y} R[d,y]. Window value=min_{y in W}(Rmonsoon_y), the driest monsoon in the window."),
    ("winter_daily_temp_max_c", "10 yr (step=1)",
     "For each year y, Twinter_max_y=max_{d in SW_y} T[d,y]. Window value=max_{y in W}(Twinter_max_y)."),
    ("winter_daily_temp_min_c", "10 yr (step=1)",
     "For each year y, Twinter_min_y=min_{d in SW_y} T[d,y]. Window value=min_{y in W}(Twinter_min_y)."),
    ("pre_monsoon_wetdry_class", "Annual transition diagnostic",
     "Ancillary wetness class for the segment immediately preceding an identified monsoon; not a core-season label."),
    ("post_monsoon_wetdry_class", "Annual transition diagnostic",
     "Ancillary wetness class for the segment immediately following an identified monsoon; not a core-season label."),
]

TABLE2_TREND_MEANINGS = {'annual_daily_temp_avg_c': ('The annual mean daily temperature, and its 10-year rolling mean, are increasing: consistent with warming of the daily-mean temperature distribution.', 'The annual mean daily temperature, and its 10-year rolling mean, are decreasing: consistent with cooling of the daily-mean temperature distribution.'), 'annual_daily_temp_min_c': ("The average of each year's coldest daily mean temperatures is increasing: the coldest annual days are becoming warmer, consistent with reduced cold-extreme severity.", "The average of each year's coldest daily mean temperatures is decreasing: the coldest annual days are becoming colder, consistent with stronger cold extremes."), 'annual_daily_temp_max_c': ("The average of each year's hottest daily mean temperatures is increasing: the hottest annual days are becoming warmer.", "The average of each year's hottest daily mean temperatures is decreasing: the hottest annual days are becoming cooler."), 'annual_rain_total_avg_mm': ('Average annual accumulated rainfall is increasing: a wetter annual rainfall total on average.', 'Average annual accumulated rainfall is decreasing: a drier annual rainfall total on average.'), 'annual_daily_rain_avg_mm_day': ('Mean rainfall per retained day is increasing. This can indicate greater daily rainfall amounts; by itself it does not establish more rainy days.', 'Mean rainfall per retained day is decreasing. This can indicate lower daily rainfall amounts; by itself it does not establish fewer rainy days.'), 'monsoon_daily_rain_avg_mm_day': ('Mean daily rainfall during the dynamically identified monsoon is increasing: higher average monsoon rainfall rate; this does not alone distinguish more rainy days from heavier rainy days.', 'Mean daily rainfall during the dynamically identified monsoon is decreasing: lower average monsoon rainfall rate; this does not alone distinguish fewer rainy days from lighter rainy days.'), 'monsoon_seasonal_rain_total_avg_mm': ('Average total rainfall in the dynamically identified monsoon is increasing: monsoon seasons are wetter in total on average.', 'Average total rainfall in the dynamically identified monsoon is decreasing: monsoon seasons are drier in total on average.'), 'monsoon_seasonal_rain_total_max_mm': ('The wettest monsoon total found within each 10-year window is increasing: the upper extreme of observed monsoon totals is rising.', 'The wettest monsoon total found within each 10-year window is decreasing: even the wettest observed monsoon totals are lower; interpret cautiously because this is an extreme statistic.'), 'monsoon_seasonal_rain_total_min_mm': ('The driest monsoon total within each 10-year window is increasing: the driest monsoons are becoming less dry in total rainfall.', 'The driest monsoon total within each 10-year window is decreasing: the lower extreme is declining, consistent with increasingly poor-rainfall/drought-prone monsoons.'), 'winter_daily_temp_max_c': ("The warmest daily mean temperature occurring during dynamically identified winter is increasing: winter's warmest days are getting warmer.", "The warmest daily mean temperature occurring during winter is decreasing: even winter's warmest days are cooler."), 'winter_daily_temp_min_c': ('The coldest daily mean temperature occurring during dynamically identified winter is increasing: winter cold extremes are becoming warmer/less cold.', 'The coldest daily mean temperature occurring during winter is decreasing: winter cold extremes are becoming colder.')}


def _table2_annual_values(daily, annual_loc):
    """Calculate Table-II annual statistics using exactly literal DOY 1..365.

    February 29 stays at DOY 60; March dates are not shifted. Only DOY 366
    (December 31 in a leap year) is excluded. A year is used only if all 365
    required DOY bins have valid daily temperature and rainfall. Missing bins
    are not imputed and annual rainfall is not rescaled to compensate for gaps.
    """
    d = daily.copy()
    d["time"] = pd.to_datetime(d["time"], errors="coerce")
    d = d.dropna(subset=["time"])
    d = d[d["time"].dt.year.between(1981, 2025)].copy()
    if d.empty:
        return pd.DataFrame(columns=["year"])
    d["year"] = d["time"].dt.year.astype(int)
    d["doy365"] = to_365_doy(d["time"])

    annual_loc = annual_loc.copy()
    if "year" not in annual_loc.columns:
        annual_loc = pd.DataFrame(columns=["year"]).set_index("year")
    else:
        annual_loc["year"] = pd.to_numeric(annual_loc["year"], errors="coerce")
        annual_loc = annual_loc.dropna(subset=["year"]).set_index("year")

    rows = []
    required_doys = np.arange(1, 366, dtype=int)
    required_features = ["temperature_2m_celsius", "precipitation_mm"]
    for year, raw_year in d.groupby("year", sort=True):
        # NaN DOY is only the leap-year DOY 366 row; Feb 29 remains DOY 60.
        raw_year = raw_year.dropna(subset=["doy365", *required_features]).copy()
        raw_year = raw_year.loc[raw_year["doy365"].between(1, 365)]
        if raw_year.empty:
            continue

        # Daily input is expected. Group defensively, then explicitly reindex the
        # 365 required DOYs so a missing day cannot be hidden by a row-count check.
        yd = raw_year.groupby("doy365").agg({
            "temperature_2m_celsius": "mean",
            "precipitation_mm": lambda s: s.sum(min_count=1),
        }).reindex(required_doys)
        if yd[required_features].isna().any().any():
            continue
        yd.index.name = "doy365"
        yd = yd.reset_index()

        if year in annual_loc.index:
            ar = annual_loc.loc[year]
            if isinstance(ar, pd.DataFrame):
                ar = ar.iloc[0]
        else:
            ar = pd.Series(dtype=float)

        t = yd["temperature_2m_celsius"].to_numpy(dtype=float)
        rain = yd["precipitation_mm"].to_numpy(dtype=float)
        row = {
            "year": int(year),
            "annual_daily_temp_avg_c": float(np.sum(t) / 365.0),
            "annual_daily_temp_min_c": float(np.min(t)),
            "annual_daily_temp_max_c": float(np.max(t)),
            "annual_rain_total_avg_mm": float(np.sum(rain)),
            "annual_daily_rain_avg_mm_day": float(np.sum(rain) / 365.0),
        }

        doy = yd["doy365"].to_numpy(dtype=float)
        for season in ("monsoon", "winter", "summer"):
            start = pd.to_numeric(
                pd.Series([ar.get(f"annual_{season}_start", np.nan)]), errors="coerce"
            ).iloc[0]
            end = pd.to_numeric(
                pd.Series([ar.get(f"annual_{season}_end", np.nan)]), errors="coerce"
            ).iloc[0]
            mask = circular_phase_mask(start, end, doy)
            if not mask.any():
                row[f"{season}_n_days"] = 0
                row[f"{season}_rain_total_mm"] = np.nan
                row[f"{season}_daily_rain_avg_mm_day"] = np.nan
                row[f"{season}_daily_temp_max_c"] = np.nan
                row[f"{season}_daily_temp_min_c"] = np.nan
            else:
                row[f"{season}_n_days"] = int(mask.sum())
                row[f"{season}_rain_total_mm"] = float(np.sum(rain[mask]))
                row[f"{season}_daily_rain_avg_mm_day"] = float(np.mean(rain[mask]))
                row[f"{season}_daily_temp_max_c"] = float(np.max(t[mask]))
                row[f"{season}_daily_temp_min_c"] = float(np.min(t[mask]))

        # Pre/post-monsoon intervals are actual intervening chronological segments.
        # Export their start/end, duration and observed weather separately from core seasons.
        for phase in ("pre_monsoon", "post_monsoon"):
            pstart = pd.to_numeric(pd.Series([ar.get(f"annual_{phase}_start_doy", np.nan)]), errors="coerce").iloc[0]
            pend = pd.to_numeric(pd.Series([ar.get(f"annual_{phase}_end_doy", np.nan)]), errors="coerce").iloc[0]
            pmask = circular_phase_mask(pstart, pend, doy)
            row[f"{phase}_n_days"] = int(pmask.sum()) if pmask.any() else 0
            row[f"{phase}_rain_total_mm"] = float(np.sum(rain[pmask])) if pmask.any() else np.nan
            row[f"{phase}_daily_rain_avg_mm_day"] = float(np.mean(rain[pmask])) if pmask.any() else np.nan
            row[f"{phase}_start_doy"] = float(pstart) if np.isfinite(pstart) else np.nan
            row[f"{phase}_end_doy"] = float(pend) if np.isfinite(pend) else np.nan
            ratio = pd.to_numeric(pd.Series([ar.get(f"annual_{phase}_rain_rate_ratio_to_monsoon", np.nan)]), errors="coerce").iloc[0]
            label = ar.get(f"annual_{phase}_wetdry_class", "not_identified_as_distinct_season")
            row[f"{phase}_rain_rate_ratio_to_monsoon"] = float(ratio) if np.isfinite(ratio) else np.nan
            row[f"{phase}_wetdry_class"] = label if isinstance(label, str) else "not_identified_as_distinct_transition"

        # These per-year columns carry the annual seasonal total; rolling-window
        # aggregation later computes the 10-year mean, maximum, and minimum.
        row["monsoon_seasonal_rain_total_avg_mm"] = row["monsoon_rain_total_mm"]
        row["monsoon_seasonal_rain_total_max_mm"] = row["monsoon_rain_total_mm"]
        row["monsoon_seasonal_rain_total_min_mm"] = row["monsoon_rain_total_mm"]
        row["winter_daily_temp_max_c"] = row["winter_daily_temp_max_c"]
        row["winter_daily_temp_min_c"] = row["winter_daily_temp_min_c"]
        rows.append(row)
    return pd.DataFrame(rows)

def _table2_make_window_series(yearly):
    """Create annual non-overlap series and 10-year sliding-window series."""
    outputs = []
    if yearly.empty:
        return pd.DataFrame()
    # Annual values are the 1-year non-overlapping series for the annual mean-temp metric.
    for _, r in yearly.iterrows():
        outputs.append({"window_type":"1 yr (no overlap)", "window_start_year":int(r.year),
                        "window_end_year":int(r.year), "window_midpoint_year":float(r.year),
                        "metric":"annual_daily_temp_avg_c", "value":r["annual_daily_temp_avg_c"],
                        "formula":"Annual mean of daily mean temperature: (1/365)*sum_d T[d,y]."})
    # 10-year windows: start=1981,...,2016; step exactly one year.
    min_year, max_year = int(yearly.year.min()), int(yearly.year.max())
    idx = yearly.set_index("year")
    for start in range(min_year, max_year - 10 + 2):
        end = start + 9
        expected = list(range(start, end + 1))
        if not set(expected).issubset(set(idx.index)):
            continue
        w = idx.loc[expected]
        metrics = {
            "annual_daily_temp_avg_c": float(w["annual_daily_temp_avg_c"].mean()),
            "annual_daily_temp_min_c": float(w["annual_daily_temp_min_c"].mean()),
            "annual_daily_temp_max_c": float(w["annual_daily_temp_max_c"].mean()),
            "annual_rain_total_avg_mm": float(w["annual_rain_total_avg_mm"].mean()),
            "annual_daily_rain_avg_mm_day": float(w["annual_daily_rain_avg_mm_day"].mean()),
            "monsoon_daily_rain_avg_mm_day": float(w["monsoon_daily_rain_avg_mm_day"].mean()),
            "monsoon_seasonal_rain_total_avg_mm": float(w["monsoon_rain_total_mm"].mean()),
            "monsoon_seasonal_rain_total_max_mm": float(w["monsoon_rain_total_mm"].max()),
            "monsoon_seasonal_rain_total_min_mm": float(w["monsoon_rain_total_mm"].min()),
            "winter_daily_temp_max_c": float(w["winter_daily_temp_max_c"].max()),
            "winter_daily_temp_min_c": float(w["winter_daily_temp_min_c"].min()),
            "summer_daily_temp_max_c": float(w["summer_daily_temp_max_c"].max()),
            "summer_daily_temp_min_c": float(w["summer_daily_temp_min_c"].min()),
            "summer_seasonal_rain_total_avg_mm": float(w["summer_rain_total_mm"].mean()),
        }
        for metric, value in metrics.items():
            outputs.append({"window_type":"10 yr (step=1)", "window_start_year":start,
                            "window_end_year":end, "window_midpoint_year":start+4.5,
                            "metric":metric, "value":value,
                            "formula":dict((m,f) for m,_,f in TABLE2_METRIC_FORMULAS).get(metric,"")})
    return pd.DataFrame(outputs)

def _table2_trend_summary(name, window_values, analyze_trends, bootstrap_reps=0):
    """Apply the joint MMK + TFPW-MK significance rule to every Table-II metric."""
    rows = []
    if window_values.empty:
        return rows
    for (window_type, metric), group in window_values.groupby(["window_type", "metric"], sort=False):
        g = group.sort_values("window_midpoint_year")
        y = pd.to_numeric(g["value"], errors="coerce").to_numpy(float)
        x = pd.to_numeric(g["window_midpoint_year"], errors="coerce").to_numpy(float)
        valid = np.isfinite(y) & np.isfinite(x)
        y, x = y[valid], x[valid]
        base = {
            "name": name, "window_type": window_type, "metric": metric,
            "n_windows": int(len(y)),
            "first_window_start": int(g["window_start_year"].min()),
            "last_window_end": int(g["window_end_year"].max()),
            "formula": dict((m, f) for m, _, f in TABLE2_METRIC_FORMULAS).get(metric, ""),
        }
        if len(y) < 8:
            rows.append({**base, "status": "insufficient_windows", "joint_significant": False})
            continue
        try:
            diag = analyze_trends(y, time=x, alpha=0.05, bootstrap_reps=0,
                                  random_state=42, require_regular_spacing=True)
            est = diag.estimates["estimate"]
            tests = diag.tests
            mmk_p = _s4_pvalue(tests.loc["Modified Mann-Kendall (Hamed-Rao)", "p_value"]) if "Modified Mann-Kendall (Hamed-Rao)" in tests.index else np.nan
            tfpw_p = _s4_pvalue(tests.loc["Trend-free pre-whitening MK (TFPW-MK)", "p_value"]) if "Trend-free pre-whitening MK (TFPW-MK)" in tests.index else np.nan
            candidate = float(est.loc["sen_slope_original"])
            joint = _s4_joint_gate(mmk_p, tfpw_p)
            rows.append({
                **base, "status": "ok",
                "sen_slope_per_year": candidate if joint else np.nan,
                "sen_slope_per_decade": candidate * 10.0 if joint else np.nan,
                "mmk_p_value": mmk_p, "tfpw_mk_p_value": tfpw_p,
                "mmk_significant": bool(np.isfinite(mmk_p) and mmk_p < 0.05),
                "tfpw_mk_significant": bool(np.isfinite(tfpw_p) and tfpw_p < 0.05),
                "joint_significant": joint,
                "trend_direction": ("increasing" if candidate > 0 else "decreasing" if candidate < 0 else "no net change") if joint else "not_confirmed",
                "diagnostic_warnings": " | ".join(getattr(diag, "warnings", []) or []),
            })
        except Exception as exc:
            rows.append({**base, "status": f"trend_error: {type(exc).__name__}: {exc}", "joint_significant": False})
    return rows


def _table2_process_one_location(name, ann, load_daily, analyze_trends, bootstrap_reps):
    """Worker for one location; returns Table-II values, trends and wet/dry rows."""
    value_rows, trend_rows, wetdry_rows = [], [], []
    try:
        d = load_daily(name).copy()
        if "time" not in d.columns:
            if isinstance(d.index, pd.DatetimeIndex):
                d = d.reset_index().rename(columns={d.index.name or "index":"time"})
            else:
                raise KeyError("daily input needs time column or DatetimeIndex")
        if "temperature_2m_celsius" not in d or "precipitation_mm" not in d:
            raise KeyError("temperature_2m_celsius and precipitation_mm are required")
        d["time"] = pd.to_datetime(d["time"], errors="coerce")
        d = d.dropna(subset=["time"])
        d = d[d.time.dt.year.between(1981, 2025)]
        d = d.set_index("time").sort_index().resample("D").agg({
            "temperature_2m_celsius":"mean",
            "precipitation_mm":lambda s:s.sum(min_count=1)
        }).dropna().reset_index()
        yearly = _table2_annual_values(d, ann)
        if not yearly.empty:
            wd_cols = [c for c in [
                "year", "pre_monsoon_n_days", "pre_monsoon_rain_total_mm",
                "pre_monsoon_daily_rain_avg_mm_day", "pre_monsoon_rain_rate_ratio_to_monsoon",
                "pre_monsoon_wetdry_class", "post_monsoon_n_days", "post_monsoon_rain_total_mm",
                "post_monsoon_daily_rain_avg_mm_day", "post_monsoon_rain_rate_ratio_to_monsoon",
                "post_monsoon_wetdry_class", "monsoon_daily_rain_avg_mm_day",
            ] if c in yearly.columns]
            if "year" in wd_cols:
                wd = yearly[wd_cols].copy()
                wd.insert(0, "name", name)
                wetdry_rows.extend(wd.to_dict("records"))
        wv = _table2_make_window_series(yearly)
        if not wv.empty:
            wv.insert(0, "name", name)
            value_rows.extend(wv.to_dict("records"))
            trend_rows.extend(_table2_trend_summary(name, wv, analyze_trends, bootstrap_reps=bootstrap_reps))
    except Exception as exc:
        trend_rows.append({"name":name,"status":f"location_error: {type(exc).__name__}: {exc}"})
    return value_rows, trend_rows, wetdry_rows


def run_table2_window_trends(locs, load_daily, annual_boundaries, analyze_trends, out_dir, bootstrap_reps=None):
    """Run Table-II for every location with bounded parallelism and visible progress."""
    os.makedirs(out_dir, exist_ok=True)
    value_rows, trend_rows, wetdry_rows = [], [], []
    if annual_boundaries is None or annual_boundaries.empty:
        raise ValueError("annual_boundaries is empty; run Section 4 first.")
    tasks = []
    for rec in locs.to_dict("records"):
        name = rec["name"]
        ann = annual_boundaries.loc[annual_boundaries["name"].eq(name)].copy()
        if not ann.empty:
            tasks.append((name, ann))
    table2_jobs = max(1, min(int(os.environ.get("CLIMATE_TABLE2_N_JOBS", "8")), int(N_JOBS), 8))
    print(f"[Table II] Processing {len(tasks)} locations; using {table2_jobs} workers. "
          "This stage computes annual and sliding 10-year metrics and their trend diagnostics.", flush=True)
    results = Parallel(n_jobs=table2_jobs, verbose=5, batch_size=1, pre_dispatch=f"{2 * table2_jobs}")(
        delayed(_table2_process_one_location)(name, ann, load_daily, analyze_trends, bootstrap_reps)
        for name, ann in tasks
    )
    for i, (vrows, trows, wrows) in enumerate(results, start=1):
        value_rows.extend(vrows)
        trend_rows.extend(trows)
        wetdry_rows.extend(wrows)
        if i % 100 == 0 or i == len(results):
            print(f"[Table II] Collected {i}/{len(results)} location results.", flush=True)
    values = pd.DataFrame(value_rows)
    trends = pd.DataFrame(trend_rows)
    if not TREND_BOOTSTRAP_CI and not trends.empty:
        trends = trends.drop(columns=[c for c in trends.columns if "ci_lower" in c.lower() or "ci_upper" in c.lower() or "ci_low" in c.lower() or "ci_high" in c.lower()], errors="ignore")
        trends = trends.drop(columns=[c for c in trends.columns if "bootstrap_block_length" in c.lower() or "bootstrap_replicates" in c.lower()], errors="ignore")
    formulas = pd.DataFrame(TABLE2_METRIC_FORMULAS, columns=["parameter","window","formula"])
    formulas["positive_trend_meaning"] = formulas["parameter"].map(lambda key: TABLE2_TREND_MEANINGS.get(key, ("Increasing values of this statistic.", "Decreasing values of this statistic."))[0])
    formulas["negative_trend_meaning"] = formulas["parameter"].map(lambda key: TABLE2_TREND_MEANINGS.get(key, ("Increasing values of this statistic.", "Decreasing values of this statistic."))[1])
    formulas["trend_interpretation_note"] = "Trend is estimated across the listed annual or overlapping 10-year window statistic; interpretation applies to that statistic, not automatically to every daily observation. Overlapping 10-year windows are dependent by construction."
    values_path = os.path.join(out_dir, "table2_temperature_rain_window_values_1981_2025.csv")
    trends_path = os.path.join(out_dir, "table2_temperature_rain_window_trends_1981_2025.csv")
    formulas_path = os.path.join(out_dir, "table2_window_formula_reference.csv")
    wetdry_path = os.path.join(out_dir, "table2_pre_post_monsoon_wetdry_annual_1981_2025.csv")
    values.to_csv(values_path, index=False)
    trends.to_csv(trends_path, index=False)
    formulas.to_csv(formulas_path, index=False)
    pd.DataFrame(wetdry_rows).to_csv(wetdry_path, index=False)
    print(f"[Table II] Saved window values: {values_path}")
    print(f"[Table II] Saved shared trend diagnostics: {trends_path}")
    print(f"[Table II] Saved formula reference: {formulas_path}")
    print(f"[Table II] Saved annual pre/post-monsoon wet/dry classifications: {wetdry_path}")
    return values, trends, formulas


def _s4_save_summary_table_png(frame, path, title, *, figsize, fontsize=8):
    """Save an additional table figure without altering the existing map layouts."""
    if frame is None or frame.empty:
        return
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    tbl = ax.table(cellText=frame.astype(str).values, colLabels=list(frame.columns),
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    tbl.scale(1.0, 1.35)
    for (ri, ci), cell in tbl.get_celld().items():
        if ri == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#e8eef2")
        else:
            cell.set_facecolor("#f7f9fa" if ri % 2 else "white")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=18)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


if "locs" in globals() and len(locs) > 0 and "india_map" in globals():
    os.makedirs(OUT, exist_ok=True)
    print("\n[Section 4] Dynamic-k Temp + Rain seasonal profiles, pooled and individually by year.")
    print("[Section 4] Fixed Temp+Rain feature space; K selected exclusively by find_shape + KneeLocator inertia elbow over eligible k=2..8. Every cluster must contain at least 4 profile points; no percentage or 30-point floor is applied. No Silhouette, CH, Davies-Bouldin or composite scores are calculated.")

    # Section 4 is independent of Section 3 cache success. Run every metadata
    # location directly from its own source CSV; one section's failure must not
    # silently remove a location from another section's planned analysis.
    section4_results = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(_s4_analyse_location)(rec) for rec in locs.to_dict("records")
    )
    climatology_rows = [x["summary"] for x in section4_results]
    annual_rows = [row for x in section4_results for row in x["annual_rows"]]
    k_audit_frames = [frame for x in section4_results for frame in x.get("k_selection_rows", []) if isinstance(frame, pd.DataFrame) and not frame.empty]
    section4_k_audit = pd.concat(k_audit_frames, ignore_index=True) if k_audit_frames else pd.DataFrame()
    section4_climatology = pd.DataFrame(climatology_rows).merge(
        locs, on="name", how="left", validate="one_to_one"
    )
    section4_annual = pd.DataFrame(annual_rows).merge(
        locs, on="name", how="left", validate="many_to_one"
    )

    # Preserve and report location-level failures instead of silently turning them
    # into missing seasonal boundaries. Optional season/transition absence is NOT
    # an analysis error; it is represented by NaN plus an identification reason.
    if "status" in section4_climatology.columns:
        _s4_error_mask = section4_climatology["status"].astype("string").str.startswith("analysis_error:", na=False)
    else:
        _s4_error_mask = pd.Series(False, index=section4_climatology.index)
    if _s4_error_mask.any():
        _s4_error_records = section4_climatology.loc[
            _s4_error_mask,
            [c for c in ["name", "status", "analysis_error", "analysis_traceback"] if c in section4_climatology.columns],
        ].copy()
        _s4_error_records.to_csv(SECTION4_OUTPUTS["errors_csv"], index=False)
        print(f"[Section 4] {_s4_error_mask.sum()} locations failed; details: {SECTION4_OUTPUTS['errors_csv']}")
    else:
        pd.DataFrame(columns=["name", "status", "analysis_error", "analysis_traceback"]).to_csv(
            SECTION4_OUTPUTS["errors_csv"], index=False
        )
        print("[Section 4] All location analyses completed without uncaught location errors.")
    _s4_success_count = int((~_s4_error_mask).sum())
    if _s4_success_count == 0:
        _first_error = (
            str(section4_climatology.loc[_s4_error_mask, "status"].iloc[0])
            if _s4_error_mask.any() else "no_section4_results"
        )
        raise RuntimeError(
            f"Section 4 produced no successful location analyses out of {len(section4_climatology)}. "
            f"First error: {_first_error}. Inspect {SECTION4_OUTPUTS['errors_csv']}."
        )
    print(f"[Section 4] { _s4_success_count }/{len(section4_climatology)} locations produced pooled results; "
          f"{int(_s4_error_mask.sum())} location errors. Nonexistent core/transition seasons remain NaN, not errors.")

    # Required plotting/trend columns are part of the stable output schema even
    # when some locations fail or a core season/transition is absent everywhere.
    for _event in SECTION4_EVENTS:
        if _event not in section4_climatology.columns:
            section4_climatology[_event] = np.nan
        _annual_event = f"annual_{_event}"
        if _annual_event not in section4_annual.columns:
            section4_annual[_annual_event] = np.nan
    for _phase in ("pre_monsoon", "post_monsoon"):
        for _suffix in ("start_doy", "end_doy", "duration_days"):
            _pooled_col = f"{_phase}_{_suffix}"
            _annual_col = f"annual_{_phase}_{_suffix}"
            if _pooled_col not in section4_climatology.columns:
                section4_climatology[_pooled_col] = np.nan
            if _annual_col not in section4_annual.columns:
                section4_annual[_annual_col] = np.nan

    # Trends come from the 45-year annual event series generated by the year-specific fits.
    print("[Section 4] Estimating boundary trends from the annual event series; this can take a while.", flush=True)
    section4_trends = _s4_build_trend_tables(section4_annual)
    if not TREND_BOOTSTRAP_CI and not section4_trends.empty:
        section4_trends = section4_trends.drop(
            columns=[c for c in section4_trends.columns if "ci_low" in c.lower() or "ci_high" in c.lower() or "ci_lower" in c.lower() or "ci_upper" in c.lower()],
            errors="ignore",
        )
        section4_trends = section4_trends.drop(
            columns=[c for c in section4_trends.columns if "bootstrap_block_length" in c.lower() or "bootstrap_replicates" in c.lower()],
            errors="ignore",
        )
    section4_wetdry = _s4_add_wetdry_summary(section4_annual)
    section4_climatology = section4_climatology.merge(section4_trends, on="name", how="left", validate="one_to_one")
    section4_climatology = section4_climatology.merge(section4_wetdry, on="name", how="left", validate="one_to_one")
    section4_annual = section4_annual.merge(section4_trends, on="name", how="left", validate="many_to_one")
    section4_annual = section4_annual.merge(section4_wetdry, on="name", how="left", validate="many_to_one")

    # Compute a stable all-India circular median per event from the pooled climatology model.
    median_by_event = {event: _s4_circular_median(section4_climatology[event]) for event in SECTION4_EVENTS}
    median_by_plot_event = {
        plot_key: _s4_circular_median(section4_climatology[pooled_col])
        for plot_key, _label, pooled_col, _annual_col in SECTION4_PLOT_EVENT_SPECS
    }
    for event, median in median_by_event.items():
        section4_climatology[f"{event}_india_median_doy"] = median
        section4_climatology[f"{event}_india_median_date"] = _s4_doy_label(median)
        section4_climatology[f"{event}_days_vs_india_median"] = [
            _s4_wrap_diff(v, median) for v in pd.to_numeric(section4_climatology[event], errors="coerce")
        ]
        section4_climatology[f"{event}_outside_30d_median_band"] = (
            section4_climatology[f"{event}_days_vs_india_median"].abs() > SECTION4_MEDIAN_DEPARTURE_RANGE
        )
        annual_event = f"annual_{event}"
        section4_annual[f"{annual_event}_days_vs_india_median"] = [
            _s4_wrap_diff(v, median) for v in pd.to_numeric(section4_annual[annual_event], errors="coerce")
        ]

    # Main outputs: one row per location (climatology + trends) and one row per location-year.
    section4_climatology.to_csv(SECTION4_OUTPUTS["climatology_csv"], index=False, float_format="%.3f")
    section4_annual.to_csv(SECTION4_OUTPUTS["annual_csv"], index=False, float_format="%.3f")
    section4_trends.to_csv(SECTION4_OUTPUTS["trend_csv"], index=False, float_format="%.3f")
    section4_k_audit.to_csv(SECTION4_OUTPUTS["k_selection_csv"], index=False, float_format="%.3f")
    selected_k_rows = section4_k_audit.loc[section4_k_audit.get("selected_k", pd.Series(dtype=bool)).fillna(False)].copy() if not section4_k_audit.empty else pd.DataFrame()
    if not selected_k_rows.empty:
        selected_k_rows.to_csv(SECTION4_OUTPUTS["k_selected_csv"], index=False, float_format="%.3f")
    else:
        pd.DataFrame(columns=["name", "fit_period", "year", "k", "inertia", "smallest_cluster_n", "smallest_cluster_pct", "required_min_cluster_n", "required_min_cluster_pct", "eligible_cluster_size", "eligible_for_knee", "selected_k", "knee_status", "decision"]).to_csv(SECTION4_OUTPUTS["k_selected_csv"], index=False)
    print(f"[Section 4] Saved inertia and cluster-size eligibility audit for every candidate k: {SECTION4_OUTPUTS['k_selection_csv']}")
    print(f"[Section 4] Saved one row per selected pooled/year k solution: {SECTION4_OUTPUTS['k_selected_csv']}")
    if not section4_k_audit.empty:
        print("\n[Section 4] K-selection audit preview (inertia, Kneedle status and >=4-point cluster guard):")
        _preview_cols = [c for c in ["name", "fit_period", "year", "k", "inertia", "feature_space", "smallest_cluster_n", "smallest_cluster_pct", "required_min_cluster_n", "required_min_cluster_pct", "eligible_cluster_size", "eligible_for_knee", "knee_status", "selected_k", "decision", "rejection_reason"] if c in section4_k_audit.columns]
        print(section4_k_audit[_preview_cols].head(20).round(3).to_string(index=False))
    print(f"[Section 4] Saved pooled 45-year dates + per-location trend summary: {SECTION4_OUTPUTS['climatology_csv']}")
    print(f"[Section 4] Saved annual date series + per-location trends: {SECTION4_OUTPUTS['annual_csv']}")
    print(f"[Section 4] Saved one-row-per-location trend table: {SECTION4_OUTPUTS['trend_csv']}")
    # Formula/methodology companion table for reproducible interpretation of every key output.
    _s4_methodology = pd.DataFrame([
        {"quantity": "Daily feature aggregation", "formula": "T_d = mean of available sub-daily 2 m air-temperature values on day d; P_d = sum of precipitation values on day d", "units": "T: deg C; P: mm/day", "notes": "Section 4 clusters only daily mean temperature and daily summed precipitation."},
        {"quantity": "365-day profile", "formula": "Tbar_j = mean(T_d | DOY365(d)=j); Pbar_j = mean(P_d | DOY365(d)=j), j=1,...,365", "units": "deg C; mm/day", "notes": "Project DOY convention: retain Feb 29 at literal DOY 60 and do not shift March dates; exclude only leap-year DOY 366 (Dec 31). Pooled model averages by these retained literal DOYs; yearly model independently builds each year's 365-row profile. Missing DOYs are circularly interpolated only when >=300 DOYs are observed."},
        {"quantity": "Feature space and dynamic K selection", "formula": "X = [7-day circular-smoothed daily mean temperature, 7-day circular-smoothed daily summed rainfall]; select K from the inertia curve using find_shape + KneeLocator over eligible K=2,...,8.", "units": "temperature (deg C), rainfall (mm/day); inertia (scaled Euclidean sum of squares)", "notes": "The feature space is fixed to Temp + Rain for every location and year; no feature-space competition is performed. K selection uses the automatically detected inertia knee only, subject to the minimum cluster-size guard. No Silhouette, Calinski-Harabasz, Davies-Bouldin or composite scores are calculated."},
        {"quantity": "Feature standardization", "formula": "z_ij = (x_ij - mean(x_j)) / sd(x_j)", "units": "dimensionless", "notes": "Applied after seven-day circular smoothing; KMeans uses Euclidean distance in standardized Temp+Rain feature space."},
        {"quantity": "Cluster-size guard", "formula": "min_c n_c >= 4", "units": "profile points", "notes": "Every candidate K is eligible only when each fitted cluster contains at least four profile points. No percentage-based or 30-observation minimum is applied."},
        {"quantity": "Core winter", "formula": "First and last valid linear segments must share a dominant K-Means cluster ID; median(T over both edge segments) must be uniquely lowest.", "units": "DOY boundaries; cluster ID", "notes": "Winter onset is the start of the last linear segment; withdrawal is the end of the first linear segment. Both edge segments are combined for the temperature-median test."},
        {"quantity": "Core monsoon", "formula": "Among chronological segments longer than the adaptive window and not identified as winter, select the unique segment with the highest median daily summed rainfall.", "units": "DOY boundaries; mm/day", "notes": "The candidate is accepted only when its median daily rainfall and observed annual rainfall total are positive. No z-score gate is applied: the former rule compared a pooled climatological candidate with a distribution of annual maxima, which are different statistical quantities. A z-score against the annual-max distribution is retained as a diagnostic only. Runner-up rainfall, rainfall gap/ratio and segment duration fraction are exported so weakly separated or unusually long wet regimes can be examined without an arbitrary fixed season-length cutoff."},
        {"quantity": "Volatility-adaptive chronological segmentation", "formula": "W=clip(4*median(raw circular same-cluster run lengths),15,31), rounded up to odd; circular one-vs-rest membership means use W; merge runs with duration <=W.", "units": "days", "notes": "A final segment is valid only when duration > W. Short runs are merged into the adjacent regime with greatest mean smoothed-membership support. No separate fixed minimum or maximum season duration is imposed."},
        {"quantity": "Core summer", "formula": "Among valid non-winter, non-accepted-monsoon segments, select the uniquely highest median daily mean temperature.", "units": "DOY boundaries; deg C", "notes": "If the maximum segment median is tied within numerical tolerance, summer is not identified. No calendar fallback is used."},
        {"quantity": "Seasonal mean temperature", "formula": "Tmean_s,y = sum_{d in D_s,y} T_d / |D_s,y|", "units": "deg C", "notes": "D_s,y is the independently identified winter, summer or monsoon interval; missing season metrics remain NaN."},
        {"quantity": "Seasonal total rainfall", "formula": "Rtotal_s,y = sum_{d in D_s,y} P_d", "units": "mm per season", "notes": "Includes observed daily summed precipitation in the selected interval; Feb 29 remains DOY 60, March dates are not shifted, and only leap-year DOY 366 (Dec 31) is excluded."},
        {"quantity": "Adjacent transition wetness diagnostics", "formula": "mean daily rain in the segment immediately before/after identified monsoon divided by monsoon mean daily rain", "units": "dimensionless ratio", "notes": "Pre/post values are retained as ancillary transition diagnostics only; they are not counted or plotted as core seasons."},
        {"quantity": "Boundary trend", "formula": "Sen slope = median[(y_j-y_i)/(year_j-year_i)] for i<j; slope is multiplied by 10 for days per decade.", "units": "days per decade", "notes": "Boundary DOYs are first unwrapped around their circular median. A boundary trend is confirmed only when BOTH Hamed–Rao MMK and Yue–Wang TFPW-MK p-values are <0.05. The original-series Sen slope is reported only after this joint gate. Bootstrap confidence intervals and ITA trend reporting are disabled."},
        {"quantity": "Seasonal climate trend", "formula": "Sen slope = median[(v_j-v_i)/(year_j-year_i)] for i<j; slope is multiplied by 10.", "units": "deg C per decade for seasonal mean T; mm per decade for seasonal total rain", "notes": "Uses the shared analyze_trends function on annual per-season metrics. A trend is confirmed only if both MMK and TFPW-MK p-values are <0.05; report original-series Sen slope only after that joint gate. Missing years suppress the two tests. Bootstrap confidence intervals and ITA trend reporting are disabled."},
        {"quantity": "Map date departure", "formula": "DeltaDOY = ((DOY - all-India circular median DOY + 182.5) mod 365) - 182.5", "units": "days", "notes": "Negative/blue indicates earlier than all-India median; positive/red indicates later; hollow grey locations indicate unidentified dates."},
    ])
    _s4_methodology.to_csv(SECTION4_OUTPUTS["methodology_csv"], index=False)
    print(f"[Section 4] Saved method/formula reference: {SECTION4_OUTPUTS['methodology_csv']}")

    # Notebook-style median departure facts and location-level grey-circle explanations.
    section4_facts, section4_grey_facts = _s4_median_fact_tables(section4_climatology, section4_annual, locs)
    section4_facts.to_csv(SECTION4_OUTPUTS["median_facts_csv"], index=False, float_format="%.3f")
    section4_grey_facts.to_csv(SECTION4_OUTPUTS["grey_facts_csv"], index=False, float_format="%.3f")
    print(f"[Section 4] Saved median-departure counts: {SECTION4_OUTPUTS['median_facts_csv']}")
    print(f"[Section 4] Saved location-level grey-circle / wetness facts: {SECTION4_OUTPUTS['grey_facts_csv']}")

    # Table 1 uses the same pooled climatology DOYs and all-India circular medians as the maps.
    _table1_rows = []
    for event, event_label in SECTION4_EVENTS.items():
        vals = pd.to_numeric(section4_climatology[event], errors="coerce")
        delta = pd.to_numeric(section4_climatology[f"{event}_days_vs_india_median"], errors="coerce")
        _table1_rows.append({
            "Season boundary": event_label,
            "All-India median date": _s4_doy_label(median_by_event[event]),
            "Locations with boundary identified": int(vals.notna().sum()),
            "More than 30 days from median": int((delta.abs() > SECTION4_MEDIAN_DEPARTURE_RANGE).sum()),
            "Boundary not identified": int(vals.isna().sum()),
        })
    table1_actual = pd.DataFrame(_table1_rows)
    table1_actual.to_csv(SECTION4_OUTPUTS["table1_csv"], index=False)
    _s4_save_summary_table_png(
        table1_actual, SECTION4_OUTPUTS["table1_png"],
        "Table 1. Actual core-season boundary dates across India, 1981–2025",
        figsize=(13, 4.5), fontsize=9,
    )

    # Table 2 is based on actual signed DOY departures from those same medians.
    table2_regional = section4_facts[[
        "event_label", "india_median_date", "region", "n_locations_total", "n_identified",
        "n_later_than_median", "n_earlier_than_median", "n_more_than_30_days_from_median",
        "n_not_identified",
    ]].rename(columns={
        "event_label": "Season boundary", "india_median_date": "Reference date",
        "region": "Region", "n_locations_total": "Total locations",
        "n_identified": "Identified locations",
        "n_later_than_median": "Later than median", "n_earlier_than_median": "Earlier than median",
        "n_more_than_30_days_from_median": ">30 days from median", "n_not_identified": "Not identified",
    })
    table2_regional.to_csv(SECTION4_OUTPUTS["table2_csv"], index=False)
    _s4_save_summary_table_png(
        table2_regional, SECTION4_OUTPUTS["table2_png"],
        "Table 2. Regional differences supported by actual seasonal-boundary values",
        figsize=(18, 13), fontsize=7,
    )

    # Dedicated annual transition table: these are chronological segments between core seasons,
    # not additional core-season labels and not a substitute for the six core boundaries.
    transition_cols = [c for c in [
        "name", "year", "annual_pre_monsoon_start_doy", "annual_pre_monsoon_end_doy",
        "annual_pre_monsoon_duration_days", "annual_pre_monsoon_rain_mm_day",
        "annual_pre_monsoon_rain_rate_ratio_to_monsoon", "annual_pre_monsoon_wetdry_class",
        "annual_post_monsoon_start_doy", "annual_post_monsoon_end_doy",
        "annual_post_monsoon_duration_days", "annual_post_monsoon_rain_mm_day",
        "annual_post_monsoon_rain_rate_ratio_to_monsoon", "annual_post_monsoon_wetdry_class",
    ] if c in section4_annual.columns]
    section4_annual[transition_cols].to_csv(SECTION4_OUTPUTS["transition_csv"], index=False)
    print(f"[Section 4] Saved Table 1: {SECTION4_OUTPUTS['table1_csv']} and PNG")
    print(f"[Section 4] Saved Table 2: {SECTION4_OUTPUTS['table2_csv']} and PNG")
    print(f"[Section 4] Saved chronological transition segments: {SECTION4_OUTPUTS['transition_csv']}")

    # Climatological maps: deviations from the all-India median, not raw DOY values.
    # Hollow grey circles denote missing/unreliable dates, as in season_doy_grey_circle_facts.ipynb.
    fig, axes = plt.subplots(
        4, 2,
        figsize=(12.5, 24),
        gridspec_kw={"wspace": 0.01, "hspace": 0.12},
    )
    last_sc = None
    plot_gdf = section4_climatology.reset_index(drop=True)
    for ax, (plot_key, label, pooled_col, _annual_col) in zip(axes.flat, SECTION4_PLOT_EVENT_SPECS):
        values = pd.to_numeric(plot_gdf[pooled_col], errors="coerce").to_numpy(float)
        last_sc, _ = _s4_draw_anomaly_map(
            ax, plot_gdf, plot_key, label + " — pooled 1981–2025 profile",
            median_by_plot_event[plot_key], values
        )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.05, wspace=0.01, hspace=0.12)
    cbar = fig.colorbar(
        last_sc, ax=list(axes.flat), orientation="horizontal",
        fraction=0.022, pad=0.02, ticks=[-30, -15, 0, 15, 30]
    )
    cbar.set_label("Days earlier (blue, negative) / later (red, positive) than the all-India median")
    fig.suptitle(
        "Data-derived core-season boundaries and transitions across India | 1981–2025\n"
        "Kneedle-selected K; volatility-adaptive chronological segmentation; daily mean temperature + daily summed rainfall",
        fontsize=16, fontweight="bold", y=0.985,
    )
    fig.savefig(SECTION4_OUTPUTS["map_png"], dpi=220, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(SECTION4_OUTPUTS["legacy_map_png"], dpi=220, bbox_inches="tight", pad_inches=0.08)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)
    print(f"[Section 4] Saved climatological boundary map: {SECTION4_OUTPUTS['map_png']}")

    # One facts line per event-region: counts above/below the median and outside the common +/-30-day scale.
    print("\n[Section 4] Behaviour relative to the all-India median:")
    for event, label in SECTION4_EVENTS.items():
        d = pd.to_numeric(section4_climatology[event], errors="coerce")
        delta = pd.to_numeric(section4_climatology[f"{event}_days_vs_india_median"], errors="coerce")
        print(f"  {label}: identified {int(d.notna().sum())}/{len(d)}; earlier {int((delta < 0).sum())}; "
              f"later {int((delta > 0).sum())}; >30 days from median {int((delta.abs() > 30).sum())}; "
              f"not identified {int(d.isna().sum())}.")
    print("\n[Section 4] Local pre/post-monsoon rainfall classification (relative to the identified monsoon run):")
    for phase in ("pre_monsoon", "post_monsoon"):
        col = f"{phase}_wetdry_class_mode"
        if col in section4_climatology:
            print(f"  {phase}:\n{section4_climatology[col].value_counts(dropna=False).to_string()}")
    if "no_separate_dry_summer" in section4_climatology:
        no_summer_n = int(section4_climatology["no_separate_dry_summer"].fillna(False).astype(bool).sum())
        print(f"\n[Section 4] Core summer not identified at {no_summer_n}/{len(section4_climatology)} locations")
    print("\n[Section 4] Dynamic k counts (pooled):")
    print(section4_climatology["k_selected_1981_2025"].value_counts(dropna=False).sort_index().to_string())
    print("\n[Section 4] Dynamic k counts (year-specific):")
    print(section4_annual["k_selected_year"].value_counts(dropna=False).sort_index().to_string())

    # Annual GIF: 45 annual refits; fixed canvas + one shared anomaly colorbar in every frame.
    if imageio is None:
        print("[Section 4] imageio unavailable; GIF skipped. Install imageio to render it.")
    else:
        print("[Section 4] Rendering 45-frame eight-panel GIF at 1.5 s/frame; fixed pooled medians and +/-30-day color scale.", flush=True)
        with imageio.get_writer(SECTION4_OUTPUTS["gif"], mode="I", duration=1.5, loop=0) as writer:
            annual_sorted = section4_annual.sort_values(["year", "name"])
            for year in SECTION4_YEARS:
                yd = annual_sorted.loc[annual_sorted["year"].eq(year)].reset_index(drop=True)
                fig, axes = plt.subplots(
                    4, 2,
                    figsize=(12.5, 24),
                    dpi=80,
                    gridspec_kw={"wspace": 0.01, "hspace": 0.12},
                )
                last_sc = None
                for ax, (plot_key, label, _pooled_col, annual_col) in zip(axes.flat, SECTION4_PLOT_EVENT_SPECS):
                    values = pd.to_numeric(yd[annual_col], errors="coerce").to_numpy(float)
                    median = median_by_plot_event[plot_key]
                    last_sc, _ = _s4_draw_anomaly_map(
                        ax, yd, plot_key,
                        f"{label} — {year} (year-specific Kneedle-selected k + adaptive segmentation)",
                        median, values
                    )
                fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.05, wspace=0.01, hspace=0.12)
                cbar = fig.colorbar(
                    last_sc, ax=list(axes.flat), orientation="horizontal",
                    fraction=0.022, pad=0.02, ticks=[-30, -15, 0, 15, 30]
                )
                cbar.set_label("Days relative to fixed pooled all-India median", fontsize=9)
                fig.suptitle(
                    f"Pan-India seasonal boundary departures — {year} | independent annual Kneedle-selected k + adaptive segmentation",
                    fontsize=15, fontweight="bold", y=0.985,
                )
                fig.canvas.draw()
                writer.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
                plt.close(fig)
                if (year - SECTION4_YEARS[0] + 1) % 5 == 0 or year == SECTION4_YEARS[-1]:
                    print(f"[Section 4 GIF] Rendered {year - SECTION4_YEARS[0] + 1}/{len(SECTION4_YEARS)} frames.", flush=True)
        print(f"[Section 4] Saved annual GIF: {SECTION4_OUTPUTS['gif']} ({len(SECTION4_YEARS)} frames)", flush=True)

    # Clear variable names for later sections / notebooks that inspect Section 4 outputs.
    season_boundaries = section4_climatology
    annual_boundaries = section4_annual
    trend_table = section4_trends

    # Table II metrics use the same dynamic annual season labels and the shared
    # Section 0 analyze_trends() function. To skip CI generation project-wide,
    # set TREND_BOOTSTRAP_CI=False; otherwise
    # the shared helper chooses the replication count from the requested CI level.
    try:
        table2_window_values, table2_window_trends, table2_formula_reference = run_table2_window_trends(
            locs=locs,
            load_daily=load_daily,
            annual_boundaries=annual_boundaries,
            analyze_trends=analyze_trends,
            out_dir=OUT,
            bootstrap_reps=0,
        )
    except Exception as exc:
        print(f"[Table II] Window-parameter diagnostics failed: {type(exc).__name__}: {exc}")
        raise
else:
    print("[Section 4] Skipped: records, locs, or india_map are not available. Run Sections 0–3 first.")
