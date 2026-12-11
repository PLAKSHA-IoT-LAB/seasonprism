#!/usr/bin/env python3
"""MODULE 5 — MOHALI THREE-FEATURE-SPACE CASE STUDY
Purpose: test the dynamic reference-free seasonal-regime workflow at Mohali across three specified meteorological feature spaces.
Inputs: Mohali hourly temperature/rainfall and associated variables in sas_nagar_1981_2025_ext.csv.
Outputs: per-space heatmaps/tables, annual boundary and K-diagnostic CSVs, boundary-trend plots, a three-panel comparison figure and summary CSV.
Method: aggregate all available hourly rows to daily representations; run the supplied three feature-space comparison using the embedded Section-0 clustering, circular-regime, DOY and trend helpers; preserve the reference-free chronological sequence, core-season tags, LDA and annual dynamic-boundary workflow. This module's minimum cluster size is >3 observations (at least 4), not the percentage guard used elsewhere.
Execution/dependency: independent Mohali case-study branch; no hard file hand-off to the Pan-India modules.

SOURCE MODULE DESCRIPTION
-------------------------
Standalone Mohali daily-aggregate three-feature-space case study (reference-free regime method).

Input: sas_nagar_1981_2025_ext.csv (default workspace path; overridable through
CLIMATOLOGY_WORKSPACE environment variable because the bundled foundation uses it).
Outputs: the three individual heatmap/table PNGs, up to three boundary-trend PNGs,
annual-boundary and K-diagnostic CSVs for each feature space, a three-panel
composite PNG, and one comparison-summary CSV under MOHALI_OUTPUT_DIR
(when launched, WORKSPACE/new_run/runs/<RUN-ID>/module_5_mohali/).

The bundled foundation defines the clustering, circular-regime, DOY and trend
helpers, imports, and workspace paths. Every fitted cluster must contain at least 4 observations (strictly more than
3); this module uses its own fixed count guard, not a percentage-based threshold. The Section 1.2 body preserves the
working reference-free chronological regime sequence, core-season tags, LDA and
annual dynamic-boundary workflow, while aggregating all available hourly rows to
a single daily representation before the three-space comparison.
"""


# ---------------- Embedded shared Section 0 foundation ----------------
"""Section 0 — Shared foundation.

Research question and methodology:
Initializes imports, scientific helper functions, trend tests, plotting conventions, and configurable input/output paths.

Expected outputs (written by this section when its required inputs and dependencies are available):
    - Shared constants, helper functions and configured workspace paths (in-memory; creates output directories).

Execution contract: this file is executed by main.py in a shared namespace so the
scientific helpers and data products created by earlier sections remain available.
The module body is intentionally kept at top level to preserve the original analysis
semantics and make every analysis step inspectable/editable.
"""

import os
import json
import math
import time
import glob
import calendar
import itertools
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from textwrap import fill
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.stats import norm, rankdata
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list, cut_tree
from scipy.spatial.distance import pdist, squareform
from scipy.interpolate import griddata
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, savgol_filter, wiener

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
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
)

try:
    import dcor as _dcor_package
except ImportError:
    _dcor_package = None

try:
    from kneed import KneeLocator
    from kneed.shape_detector import find_shape
except ImportError:
    try:
        from kneed import KneeLocator, find_shape
    except ImportError:
        KneeLocator = None
        find_shape = None

try:
    import imageio.v2 as imageio
except ImportError:
    try:
        import imageio
    except ImportError:
        imageio = None

from PIL import Image

try:
    from IPython.display import display
except ImportError:
    display = print

warnings.filterwarnings("ignore")

def to_365_doy(times):
    """Return literal Gregorian DOY, retaining Feb 29 (DOY 60) and excluding only DOY 366.

    March dates are not shifted in leap years. Consequently, leap-year December 31
    (DOY 366) becomes NaN, while February 29 remains part of the 365-index profile.
    This helper is for 365-day DOY-aligned analyses; full-year annual totals should
    continue to use all observed dates unless their method explicitly requires a 365-day
    profile.
    """
    dt = pd.to_datetime(pd.Series(times), errors="coerce")
    doy = dt.dt.dayofyear.astype(float)
    return doy.where(doy.le(365))


def circular_phase_mask(start_doy, end_doy, doys):
    """Return an inclusive circular interval mask on a literal 1..365 DOY calendar.

    Missing/invalid DOYs are always False. An interval that crosses New Year (for
    example, 340..70) is handled through modular arithmetic.
    """
    values = pd.to_numeric(pd.Series(doys), errors="coerce").to_numpy(dtype=float)
    try:
        start = float(start_doy)
        end = float(end_doy)
    except (TypeError, ValueError, OverflowError):
        return np.zeros(len(values), dtype=bool)
    if not (np.isfinite(start) and np.isfinite(end)):
        return np.zeros(len(values), dtype=bool)
    start_i = int(round(start))
    end_i = int(round(end))
    if not (1 <= start_i <= 365 and 1 <= end_i <= 365):
        return np.zeros(len(values), dtype=bool)
    valid = np.isfinite(values) & (values >= 1) & (values <= 365)
    span = (end_i - start_i) % 365 + 1
    delta = (np.zeros(len(values), dtype=int) - start_i) % 365
    delta[valid] = (values[valid].astype(int) - start_i) % 365
    return valid & (delta < span)

# Shared one-dimensional distance-correlation implementation. Section 7 calculates
# and caches the matrices; Section 14 reuses those exact matrices when profiles match.
def centered_distance_matrix(x: np.ndarray) -> np.ndarray:
    """Biased sample doubly-centred absolute-distance matrix."""
    x = np.asarray(x, dtype=float).ravel()
    distance = np.abs(x[:, None] - x[None, :])
    return (
        distance
        - distance.mean(axis=0, keepdims=True)
        - distance.mean(axis=1, keepdims=True)
        + distance.mean()
    )


def dcor_1d(x: np.ndarray, y: np.ndarray, A=None, B=None) -> float:
    """Return distance correlation, using the package or a biased estimator fallback."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.size != y.size or x.size < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        return np.nan
    if _dcor_package is not None:
        return float(_dcor_package.distance_correlation(x, y))
    if A is None:
        A = centered_distance_matrix(x)
    if B is None:
        B = centered_distance_matrix(y)
    vx = float(np.mean(A * A))
    vy = float(np.mean(B * B))
    if vx <= 0 or vy <= 0:
        return np.nan
    dcov2 = float(np.mean(A * B))
    return float(np.sqrt(max(dcov2, 0.0) / np.sqrt(vx * vy)))


def distance_correlation_matrix(climatology, variable_names):
    """Calculate a symmetric pairwise dCor matrix for finite climatology profiles."""
    X = climatology[list(variable_names)].to_numpy(dtype=float)
    if X.shape[0] != 365:
        raise ValueError(f"Expected 365 observations per profile, got {X.shape[0]}.")
    if not np.isfinite(X).all():
        raise ValueError("Input data contain NaN or infinite values.")
    n_variables = len(variable_names)
    matrix = np.eye(n_variables, dtype=float)
    centered = {i: centered_distance_matrix(X[:, i]) for i in range(n_variables)}
    for i in range(n_variables):
        for j in range(i + 1, n_variables):
            value = dcor_1d(X[:, i], X[:, j], centered[i], centered[j])
            if not np.isfinite(value):
                raise ValueError(f"Undefined dCor for {variable_names[i]} vs {variable_names[j]}.")
            matrix[i, j] = matrix[j, i] = value
    return pd.DataFrame(matrix, index=variable_names, columns=variable_names)

DCOR_PROFILE_CACHE = {}

# ==============================================================================

# SHARED CLUSTER-SELECTION AND SEASONAL WET/DRY HELPERS
# ==============================================================================
MIN_CLUSTER_SIZE_EXCLUSIVE = 3

def _cluster_min_size(n_samples: int) -> int:
    """Return the fixed minimum cluster count: strictly greater than 3.

    A cluster is eligible only when it contains at least 4 observations.
    This is an absolute count rule, not a percentage of the dataset size.
    """
    n_samples = int(n_samples)
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    return MIN_CLUSTER_SIZE_EXCLUSIVE + 1


def _minmax_goodness(values, higher_is_better=True):
    """Min-max normalize finite values; invert normalized values when lower is better."""
    x = pd.to_numeric(pd.Series(values), errors="coerce").astype(float)
    out = pd.Series(np.nan, index=x.index, dtype=float)
    ok = x.notna() & np.isfinite(x)
    if not ok.any():
        return out
    lo, hi = float(x.loc[ok].min()), float(x.loc[ok].max())
    if np.isclose(lo, hi):
        # No discrimination from this metric: assign neutral equal credit.
        out.loc[ok] = 0.5
    else:
        scaled = (x.loc[ok] - lo) / (hi - lo)
        out.loc[ok] = scaled if higher_is_better else 1.0 - scaled
    return out


def select_feature_space(feature_spaces=None, *, diagnostics=None,
                         feature_col="feature_space", score_col="composite_score",
                         k_values=range(2, 9), min_eligible_k=1,
                         random_state=42, n_init=10, scale=True):
    """Select the feature space with the highest mean eligible-k composite score.

    Pass either ``feature_spaces={name: X}`` to evaluate raw matrices, or an existing
    candidate-diagnostics DataFrame via ``diagnostics=...``. Raw-matrix mode evaluates
    KMeans for each feasible k. For both metrics modes, Silhouette and CH are min-max
    normalized (higher is better), DB is min-max normalized then inverted (1-minmax(DB)),
    and the equal-weight mean is the composite. A feature space wins by its *mean score
    across all eligible k values*, not by its single best k. No fallback to ineligible
    trials is made. Returns a dict with selected_feature_space, summary and diagnostics.
    """
    if diagnostics is not None:
        audit = diagnostics.copy()
        if feature_col not in audit:
            for alt in ("feature_space", "features", "space_id"):
                if alt in audit:
                    feature_col = alt
                    break
        if feature_col not in audit:
            raise ValueError(f"Diagnostics require a '{feature_col}' column")
        if score_col in audit:
            # Already-normalized per-k composite from the caller: average only eligible rows.
            if "smallest_cluster_n" in audit:
                # Re-evaluate against the fixed absolute three-row minimum.
                if "n_samples" not in audit.columns:
                    raise ValueError("Diagnostics need n_samples for the >3-observation cluster-size guard")
                required = pd.to_numeric(audit["n_samples"], errors="coerce").map(
                    lambda n: _cluster_min_size(int(n)) if pd.notna(n) and int(n) > 0 else np.nan
                )
                eligible = pd.to_numeric(audit["smallest_cluster_n"], errors="coerce") >= required
            elif "eligible_cluster_size" in audit:
                eligible = audit["eligible_cluster_size"].astype(bool)
            else:
                eligible = pd.Series(False, index=audit.index)
            use = audit.loc[eligible & pd.to_numeric(audit[score_col], errors="coerce").notna()]
            if use.empty:
                raise ValueError("No eligible feature-space/k diagnostics to score")
            summary = use.groupby(feature_col, as_index=False).agg(
                mean_composite_score=(score_col, "mean"),
                eligible_k_count=("k", "nunique") if "k" in use else (score_col, "count"),
            )
            summary = summary[summary["eligible_k_count"] >= int(min_eligible_k)]
            if summary.empty:
                raise ValueError("No feature space meets min_eligible_k")
            summary = summary.sort_values(["mean_composite_score", feature_col], ascending=[False, True])
            winner = str(summary.iloc[0][feature_col])
            return {"selected_feature_space": winner, "summary": summary,
                    "diagnostics": audit, "score_definition": "mean eligible-k composite"}

        required = {"k", "silhouette", "calinski_harabasz", "davies_bouldin"}
        if not required.issubset(audit.columns):
            raise ValueError(f"Diagnostics missing columns: {sorted(required-set(audit.columns))}")
        if "smallest_cluster_n" not in audit:
            raise ValueError("Diagnostics must contain smallest_cluster_n for the >=3% cluster-share guard")
        # Recompute the eligibility guard instead of trusting stale diagnostics.
        if "n_samples" not in audit.columns:
            raise ValueError("Diagnostics need n_samples for the >3-observation cluster-size guard")
        audit["required_min_cluster_n"] = pd.to_numeric(audit["n_samples"], errors="coerce").map(
            lambda n: _cluster_min_size(int(n)) if pd.notna(n) and int(n) > 0 else np.nan
        )
        audit["eligible_cluster_size"] = (
            pd.to_numeric(audit["smallest_cluster_n"], errors="coerce") >= audit["required_min_cluster_n"]
        )
        valid = audit["eligible_cluster_size"].astype(bool) & np.isfinite(audit[["silhouette", "calinski_harabasz", "davies_bouldin"]].to_numpy(float)).all(axis=1)
        if not valid.any():
            raise ValueError("No eligible feature-space/k trials")
        audit["silhouette_minmax_score"] = np.nan
        audit["ch_minmax_score"] = np.nan
        audit["db_inverse_minmax_score"] = np.nan
        audit.loc[valid, "silhouette_minmax_score"] = _minmax_goodness(audit.loc[valid, "silhouette"], True)
        audit.loc[valid, "ch_minmax_score"] = _minmax_goodness(audit.loc[valid, "calinski_harabasz"], True)
        audit.loc[valid, "db_inverse_minmax_score"] = _minmax_goodness(audit.loc[valid, "davies_bouldin"], False)
        audit["composite_score"] = audit[["silhouette_minmax_score", "ch_minmax_score", "db_inverse_minmax_score"]].mean(axis=1)
        use = audit.loc[valid]
        summary = use.groupby(feature_col, as_index=False).agg(
            mean_composite_score=("composite_score", "mean"),
            eligible_k_count=("k", "nunique"),
            eligible_k_values=("k", lambda x: tuple(sorted(set(map(int, x))))),
        )
        summary = summary[summary["eligible_k_count"] >= int(min_eligible_k)]
        if summary.empty:
            raise ValueError("No feature space meets min_eligible_k")
        summary = summary.sort_values(["mean_composite_score", feature_col], ascending=[False, True])
        winner = str(summary.iloc[0][feature_col])
        return {"selected_feature_space": winner, "summary": summary,
                "diagnostics": audit, "score_definition": "mean eligible-k composite"}

    if not feature_spaces:
        raise ValueError("Supply feature_spaces or diagnostics")
    rows=[]
    for name, raw in feature_spaces.items():
        X=np.asarray(raw, dtype=float)
        if X.ndim != 2 or X.shape[0] < 3 or X.shape[1] < 1 or not np.isfinite(X).all():
            raise ValueError(f"Feature space {name!r} must be a finite 2-D matrix")
        if scale:
            X=StandardScaler().fit_transform(X)
        guard = _cluster_min_size(len(X))
        max_feasible=min(len(X)-1, np.unique(X, axis=0).shape[0])
        for k in sorted(set(int(v) for v in k_values)):
            row={"feature_space":str(name),"k":k,"n_samples":len(X),"required_min_cluster_n":guard,
                 "smallest_cluster_n":np.nan,"inertia":np.nan,"silhouette":np.nan,
                 "calinski_harabasz":np.nan,"davies_bouldin":np.nan,"eligible_cluster_size":False,
                 "rejection_reason":""}
            if k < 2 or k > max_feasible:
                row["rejection_reason"]="k infeasible for sample/distinct-row count"; rows.append(row); continue
            try:
                km=KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
                labels=km.fit_predict(X); counts=np.bincount(labels, minlength=k)
                row["inertia"]=float(km.inertia_); row["smallest_cluster_n"]=int(counts.min())
                row["eligible_cluster_size"]=bool(counts.min() >= guard)
                if row["eligible_cluster_size"]:
                    row["silhouette"]=float(silhouette_score(X, labels, sample_size=min(2000,len(X)), random_state=random_state))
                    row["calinski_harabasz"]=float(calinski_harabasz_score(X, labels))
                    row["davies_bouldin"]=float(davies_bouldin_score(X, labels))
                else:
                    row["rejection_reason"]=f"smallest cluster {counts.min()} < required {guard}"
            except Exception as e:
                row["rejection_reason"]=f"{type(e).__name__}: {e}"
            rows.append(row)
    audit=pd.DataFrame(rows)
    result=select_feature_space(diagnostics=audit, feature_col="feature_space", min_eligible_k=min_eligible_k)
    result["diagnostics"]=result["diagnostics"].merge(audit[["feature_space","k","inertia","rejection_reason"]], on=["feature_space","k"], how="left", suffixes=("","_raw"))
    return result


def select_optimal_k(X_or_diagnostics, *, k_values=range(2, 9), scale=True,
                     random_state=42, n_init=10, max_iter=300,
                     silhouette_sample_size=2000):
    """Select k by an inertia knee, requiring every cluster to contain >=3% of rows.

    No absolute 30-observation floor or cap is applied. Candidate and final refit
    both use the same percentage-based eligibility guard.
    Shape and direction are inferred using kneed.find_shape and
    KneeLocator. If no valid knee exists, selected_k is None; no fixed-k or
    composite-score fallback is substituted.
    """
    if KneeLocator is None or find_shape is None:
        raise ImportError("select_optimal_k requires kneed.KneeLocator and kneed.find_shape")
    k_values = sorted(set(int(v) for v in k_values))
    if not k_values:
        raise ValueError("k_values must contain at least one candidate")
    model=None; scaler=None; X=None
    if isinstance(X_or_diagnostics, pd.DataFrame):
        d=X_or_diagnostics.copy()
        required={"k","inertia"}
        if not required.issubset(d.columns):
            raise ValueError(f"K diagnostics must contain {sorted(required)}")
        if "smallest_cluster_n" not in d or "n_samples" not in d:
            raise ValueError("K diagnostics must contain smallest_cluster_n and n_samples for the >=3% guard")
        d["min_cluster_size_required"] = pd.to_numeric(d["n_samples"], errors="coerce").map(
            lambda n: _cluster_min_size(int(n)) if pd.notna(n) and int(n) > 0 else np.nan
        )
        eligible = pd.to_numeric(d["smallest_cluster_n"], errors="coerce") >= d["min_cluster_size_required"]
        d["eligible_cluster_size"] = eligible
        d["eligible_for_knee"]=eligible & np.isfinite(pd.to_numeric(d["inertia"], errors="coerce"))
        d["selected_k_by_knee"]=False
        d["knee_status"]="not_eligible"
        # Preserve composite-score diagnostics used by existing audit/report tables;
        # these scores do not determine the selected k.
        pool = d.loc[d["eligible_for_knee"]].copy()
        d["silhouette_minmax_score"] = np.nan
        d["ch_minmax_score"] = np.nan
        d["db_inverse_minmax_score"] = np.nan
        d["composite_k_score"] = np.nan
        if not pool.empty and {"silhouette", "calinski_harabasz", "davies_bouldin"}.issubset(pool.columns):
            d.loc[pool.index, "silhouette_minmax_score"] = _minmax_goodness(pool["silhouette"], True)
            d.loc[pool.index, "ch_minmax_score"] = _minmax_goodness(pool["calinski_harabasz"], True)
            d.loc[pool.index, "db_inverse_minmax_score"] = _minmax_goodness(pool["davies_bouldin"], False)
            d.loc[pool.index, "composite_k_score"] = d.loc[pool.index, ["silhouette_minmax_score", "ch_minmax_score", "db_inverse_minmax_score"]].mean(axis=1)
        d["chosen_by_composite_score"] = False
        if d["composite_k_score"].notna().any():
            best_idx = d["composite_k_score"].idxmax()
            d.loc[best_idx, "chosen_by_composite_score"] = True
        d["size_guard_fallback_used"] = False
        candidates=d.loc[d["eligible_for_knee"]].sort_values("k")
    else:
        X=np.asarray(X_or_diagnostics, dtype=float)
        if X.ndim != 2 or X.shape[0] < 3 or not np.isfinite(X).all():
            raise ValueError("X must be a finite 2-D feature matrix with >=3 rows")
        if scale:
            scaler=StandardScaler(); X=scaler.fit_transform(X)
        guard = _cluster_min_size(len(X))
        rows=[]
        max_k=min(max(k_values), len(X)-1, np.unique(X,axis=0).shape[0])
        for k in k_values:
            row={"k":k,"n_samples":len(X),"smallest_cluster_n":np.nan,
                 "min_cluster_size_required":guard,"inertia":np.nan,"silhouette":np.nan,
                 "calinski_harabasz":np.nan,"davies_bouldin":np.nan,"eligible_cluster_size":False,
                 "rejection_reason":""}
            if k<2 or k>max_k:
                row["rejection_reason"]="k infeasible"; rows.append(row); continue
            try:
                km=KMeans(n_clusters=k,random_state=random_state,n_init=n_init,max_iter=max_iter)
                labels=km.fit_predict(X); counts=np.bincount(labels,minlength=k)
                row["inertia"]=float(km.inertia_); row["smallest_cluster_n"]=int(counts.min())
                row["eligible_cluster_size"]=bool(counts.min()>=guard)
                if row["eligible_cluster_size"]:
                    if int(silhouette_sample_size) < 2:
                        raise ValueError("silhouette_sample_size must be at least 2")
                    row["silhouette"]=float(silhouette_score(X,labels,sample_size=min(int(silhouette_sample_size),len(X)),random_state=random_state))
                    row["calinski_harabasz"]=float(calinski_harabasz_score(X,labels))
                    row["davies_bouldin"]=float(davies_bouldin_score(X,labels))
                else: row["rejection_reason"]=f"smallest cluster {counts.min()} < required {guard}"
            except Exception as e: row["rejection_reason"]=f"{type(e).__name__}: {e}"
            rows.append(row)
        d = pd.DataFrame(rows)
        d["eligible_for_knee"] = (
            d["eligible_cluster_size"].astype(bool)
            & np.isfinite(pd.to_numeric(d["inertia"], errors="coerce"))
        )
        d["selected_k_by_knee"] = False
        d["knee_status"] = "not_eligible"
        d.loc[d["eligible_for_knee"], "knee_status"] = "eligible_for_knee"

        # Keep the diagnostics schema identical to the DataFrame-input path.
        # These composite scores are descriptive audit metrics only; inertia
        # and KneeLocator remain the sole mechanism for selecting k.
        score_columns = ["silhouette", "calinski_harabasz", "davies_bouldin"]
        score_pool_mask = d["eligible_for_knee"] & np.isfinite(
            d[score_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        ).all(axis=1)
        score_pool = d.loc[score_pool_mask]

        d["silhouette_minmax_score"] = np.nan
        d["ch_minmax_score"] = np.nan
        d["db_inverse_minmax_score"] = np.nan
        d["composite_k_score"] = np.nan
        if not score_pool.empty:
            d.loc[score_pool.index, "silhouette_minmax_score"] = _minmax_goodness(
                score_pool["silhouette"], higher_is_better=True
            )
            d.loc[score_pool.index, "ch_minmax_score"] = _minmax_goodness(
                score_pool["calinski_harabasz"], higher_is_better=True
            )
            d.loc[score_pool.index, "db_inverse_minmax_score"] = _minmax_goodness(
                score_pool["davies_bouldin"], higher_is_better=False
            )
            d.loc[score_pool.index, "composite_k_score"] = d.loc[
                score_pool.index,
                ["silhouette_minmax_score", "ch_minmax_score", "db_inverse_minmax_score"],
            ].mean(axis=1)

        d["chosen_by_composite_score"] = False
        valid_composite = pd.to_numeric(d["composite_k_score"], errors="coerce").notna()
        if valid_composite.any():
            best_idx = d.loc[valid_composite, "composite_k_score"].idxmax()
            d.loc[best_idx, "chosen_by_composite_score"] = True

        # No fallback is performed by this selector; make the field explicit
        # for downstream audit tables and reports.
        d["size_guard_fallback_used"] = False
        candidates = d.loc[d["eligible_for_knee"]].sort_values("k")
    result={"selected_k":None,"diagnostics":d,"status":"no_knee_found","message":"No defensible inertia knee was identified.",
            "curve":None,"direction":None,"knee_locator":None,"model":model,"scaler":scaler,"X_scaled":X}
    if len(candidates)<3:
        result.update(status="insufficient_eligible_k",message=f"Only {len(candidates)} eligible k values; at least 3 are needed for knee detection.")
        result["diagnostics"]=d
        return result
    x=candidates["k"].to_numpy(int); y=candidates["inertia"].to_numpy(float)
    try:
        direction,curve=find_shape(x,y)
        kl=KneeLocator(x,y,curve=curve,direction=direction)
        result.update(curve=curve,direction=direction,knee_locator=kl)
        knee=kl.knee
        if knee is None or int(knee) not in set(x):
            result["message"]="KneeLocator returned no knee among eligible k values. No fallback k was used."
        else:
            result.update(selected_k=int(knee),status="ok",message=f"Selected k={int(knee)} by inertia elbow.")
            d.loc[d["k"].eq(int(knee)),"selected_k_by_knee"]=True
            d.loc[d["k"].eq(int(knee)),"knee_status"]="selected"
            if X is not None:
                model=KMeans(n_clusters=int(knee),random_state=random_state,n_init=n_init,max_iter=max_iter)
                labels=model.fit_predict(X); counts=np.bincount(labels,minlength=int(knee))
                guard=int(d.loc[d["k"].eq(int(knee)),"min_cluster_size_required"].iloc[0])
                if counts.min()<guard:
                    result.update(selected_k=None,status="selected_k_failed_cluster_guard",message="Refitted elbow solution failed the minimum-size guard.",model=None)
                else: result["model"]=model
    except Exception as e:
        result.update(status="knee_detection_error",message=f"{type(e).__name__}: {e}")
    result["diagnostics"]=d
    return result




# ==============================================================================


ArrayLike = Union[Sequence[float], np.ndarray, pd.Series]


def _coerce_input(
    y: ArrayLike,
    time: Optional[Sequence[Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, pd.Index]:
    """Return clean y, numeric time, original positions, unit label, index."""
    if isinstance(y, pd.Series):
        raw_y = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
        if time is None:
            if isinstance(y.index, pd.DatetimeIndex):
                time = y.index
            else:
                time = None
    else:
        raw_y = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)

    n0 = len(raw_y)
    if n0 < 8:
        raise ValueError("At least 8 finite observations are required for these diagnostics.")

    if time is None:
        x = np.arange(n0, dtype=float)
        unit = "observation"
        index = pd.RangeIndex(n0)
    else:
        if len(time) != n0:
            raise ValueError("time and y must have the same length.")
        ts = pd.Index(time)
        if isinstance(ts, pd.DatetimeIndex) or pd.api.types.is_datetime64_any_dtype(ts.dtype):
            dt = pd.DatetimeIndex(ts)
            origin = dt[0]
            x = np.asarray((dt - origin).total_seconds(), dtype=float) / (365.2425 * 24 * 3600)
            unit = "year"
            index = dt
        else:
            x = pd.to_numeric(pd.Series(time), errors="coerce").to_numpy(dtype=float)
            unit = "time unit"
            index = pd.Index(time)

    mask = np.isfinite(raw_y) & np.isfinite(x)
    clean_y = raw_y[mask]
    clean_x = x[mask]
    clean_index = index[mask] if len(index) == len(mask) else pd.RangeIndex(len(clean_y))
    if len(clean_y) < 8:
        raise ValueError("Fewer than 8 finite y/time pairs remain after removing missing values.")
    if np.any(np.diff(clean_x) <= 0):
        raise ValueError("time must be strictly increasing and contain no duplicate timestamps.")
    positions = np.flatnonzero(mask).astype(float)
    return clean_y, clean_x, positions, unit, pd.Index(clean_index)

def _check_regular_spacing(x: np.ndarray, tolerance: float = 1e-5) -> None:
    dx = np.diff(x)
    reference = float(np.median(dx))
    if reference <= 0 or not np.allclose(dx, reference, rtol=tolerance, atol=tolerance * max(1.0, abs(reference))):
        raise ValueError(
            "MMK/TFPW currently require equally spaced observations. The supplied time values "
            "are irregular after missing observations are removed."
        )

def _sen_slope(x: np.ndarray, y: np.ndarray, max_pairs: int) -> float:
    """Exact Theil-Sen slope (median of all pairwise slopes)."""
    n = len(y)
    pair_count = n * (n - 1) // 2
    if pair_count > max_pairs:
        raise ValueError(
            f"Exact Sen slope requires {pair_count:,} pairwise slopes, above max_pairs={max_pairs:,}."
        )
    i, j = np.triu_indices(n, k=1)
    slopes = (y[j] - y[i]) / (x[j] - x[i])
    return float(np.median(slopes))

def _sen_intercept(x: np.ndarray, y: np.ndarray, slope: float) -> float:
    return float(np.median(y - slope * x))

def _mk_s_and_var(y: np.ndarray) -> tuple[float, float, float]:
    """Mann-Kendall S, tie-adjusted variance, and Kendall tau."""
    y = np.asarray(y, dtype=float)
    n = y.size
    s = 0.0
    chunk = 512
    for start in range(0, n - 1, chunk):
        idx = np.arange(start, min(start + chunk, n - 1))
        diffs = y[None, :] - y[idx, None]
        cols = np.arange(n)[None, :]
        valid = cols > idx[:, None]
        s += float(np.sign(diffs[valid]).sum())
    _, counts = np.unique(y, return_counts=True)
    tie_term = np.sum(counts * (counts - 1) * (2 * counts + 5))
    var_s = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0
    tau_den = n * (n - 1) / 2.0
    tau = float(s / tau_den) if tau_den else np.nan
    return s, float(max(var_s, 0.0)), tau

def _mk_test(y: np.ndarray, alpha: float = 0.05, variance_factor: float = 1.0) -> dict[str, Any]:
    s, var_s, tau = _mk_s_and_var(y)
    adjusted_var = var_s * max(float(variance_factor), 1e-12)
    if adjusted_var <= 0:
        z = 0.0
        p = 1.0
    elif s > 0:
        z = (s - 1.0) / np.sqrt(adjusted_var)
        p = float(2 * norm.sf(abs(z)))
    elif s < 0:
        z = (s + 1.0) / np.sqrt(adjusted_var)
        p = float(2 * norm.sf(abs(z)))
    else:
        z = 0.0
        p = 1.0
    # This is a component test only. Do not classify a trend from either
    # p-value in isolation; the joint MMK + TFPW-MK rule is applied centrally.
    return {
        "S": float(s),
        "variance_S": float(adjusted_var),
        "z": float(z),
        "p_value": p,
        "kendall_tau": tau,
    }

def _acf_biased(values: np.ndarray, nlags: int) -> np.ndarray:
    """Biased sample autocorrelation."""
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

def _hamed_rao_mmk(y: np.ndarray, slope_per_step: float, alpha: float) -> dict[str, Any]:
    """Hamed-Rao variance-corrected Modified Mann-Kendall test."""
    n = len(y)
    s, base_var, tau = _mk_s_and_var(y)
    if n < 3 or base_var <= 0:
        return _mk_test(y, alpha)
    detrended = y - np.arange(1, n + 1, dtype=float) * slope_per_step
    ranks = rankdata(detrended, method="average")
    acf = _acf_biased(ranks, nlags=n - 1)
    bound = norm.ppf(1 - alpha / 2) / np.sqrt(n)
    terms = []
    for k in range(1, n):
        if abs(acf[k]) > bound:
            terms.append((n - k) * (n - k - 1) * (n - k - 2) * acf[k])
    sn = float(np.sum(terms)) if terms else 0.0
    correction = 1 + (2 / (n * (n - 1) * (n - 2))) * abs(sn)
    result = _mk_test(y, alpha, variance_factor=correction)
    result["variance_correction_factor"] = float(correction)
    result["base_variance_S"] = float(base_var)
    result["kendall_tau"] = tau
    return result

def _tfpw_test(y: np.ndarray, slope_per_step: float, alpha: float) -> tuple[dict[str, Any], np.ndarray, float]:
    """Trend-free pre-whitening MK test and trend-restored diagnostic series."""
    n = len(y)
    trend = np.arange(1, n + 1, dtype=float) * slope_per_step
    detrended = y - trend
    acf1 = float(_acf_biased(detrended, nlags=1)[1])
    whitened_resid = detrended[1:] - acf1 * detrended[:-1]
    restored = whitened_resid + np.arange(1, n, dtype=float) * slope_per_step
    test = _mk_test(restored, alpha)
    test["lag1_autocorrelation_detrended"] = acf1
    test["n_tested"] = int(len(restored))
    return test, restored, acf1


# -----------------------------------------------------------------------------
# Common trend engine: exactly the two specified significance tests.
# A reported Sen slope is conditional on BOTH tests having p < 0.05.
# -----------------------------------------------------------------------------
ALPHA_TREND = 0.05

@dataclass
class TrendDiagnostics:
    estimates: pd.DataFrame
    tests: pd.DataFrame
    transformed_series: pd.DataFrame
    warnings: list[str]
    time_unit: str
    alpha: float

    def plot(self, figsize=(12, 5)):
        """Plot the original series and its Sen line, plus the two required test p-values."""
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        t = self.transformed_series["time_numeric"].to_numpy(float)
        y = self.transformed_series["observed"].to_numpy(float)
        slope = float(self.estimates.loc["sen_slope_original", "estimate"])
        intercept = float(self.estimates.loc["sen_intercept_original", "estimate"])
        axes[0].plot(t, y, marker="o", ms=3, lw=1, label="Observed")
        # A Sen line is presented as a trend only after BOTH required tests pass.
        jointly_significant = _both_tests_significant(self, self.alpha)
        if jointly_significant:
            axes[0].plot(t, intercept + slope*t, lw=2, label="Original-series Sen slope (jointly significant)")
            axes[0].set_title("Statistically significant trend")
        else:
            axes[0].set_title("No statistically significant trend (joint rule not met)")
        axes[0].set_xlabel(f"Time ({self.time_unit})")
        axes[0].set_ylabel("Value")
        axes[0].legend()
        p = self.tests["p_value"]
        axes[1].bar(["Hamed–Rao MMK", "Yue–Wang TFPW-MK"], [p.iloc[0], p.iloc[1]])
        axes[1].axhline(self.alpha, color="black", ls="--", lw=1, label=f"alpha={self.alpha:g}")
        axes[1].set_ylabel("p-value")
        axes[1].set_ylim(0, min(1, max(0.1, float(np.nanmax(p))*1.15)))
        axes[1].tick_params(axis="x", rotation=15)
        axes[1].legend()
        fig.tight_layout()
        return fig


def analyze_trends(y, time=None, *, alpha=ALPHA_TREND, max_pairs=5_000_000,
                   require_regular_spacing=True):
    """Calculate original-series Sen slope and Hamed–Rao MMK / Yue–Wang TFPW-MK.

    The two autocorrelation-aware tests are the only significance tests. No
    confidence interval is calculated. For annual trend
    inference, callers should supply the complete equally spaced annual sequence.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    y_clean, x, original_positions, time_unit, clean_index = _coerce_input(y, time)
    regular = True
    try:
        if len(original_positions) > 1 and not np.all(np.diff(original_positions) == 1):
            raise ValueError("Missing observations create gaps in the original sequence.")
        _check_regular_spacing(x)
    except ValueError:
        regular = False
        if require_regular_spacing:
            raise

    slope = _sen_slope(x, y_clean, max_pairs=max_pairs)
    intercept = _sen_intercept(x, y_clean, slope)
    estimates = pd.DataFrame(
        {"estimate": [slope, intercept],
         "interpretation": ["Exact original-series Sen slope", "Median(y - Sen slope × time)"]},
        index=["sen_slope_original", "sen_intercept_original"],
    )

    test_rows = []
    warnings_out = []
    if regular and len(y_clean) >= 8:
        ordinal = np.arange(len(y_clean), dtype=float)
        slope_per_step = _sen_slope(ordinal, y_clean, max_pairs=max_pairs)
        mmk = _hamed_rao_mmk(y_clean, slope_per_step, alpha)
        tfpw, _restored, _acf1 = _tfpw_test(y_clean, slope_per_step, alpha)
        # Retain each method's p-value for audit, but do not label either test
        # individually as a significant trend. The joint rule is applied by callers.
        test_rows = [
            {"method": "Modified Mann-Kendall (Hamed-Rao)",
             "p_value": float(mmk["p_value"]), "z": float(mmk.get("z", np.nan)),
             "kendall_tau": float(mmk.get("kendall_tau", np.nan))},
            {"method": "Trend-free pre-whitening MK (TFPW-MK)",
             "p_value": float(tfpw["p_value"]), "z": float(tfpw.get("z", np.nan)),
             "kendall_tau": float(tfpw.get("kendall_tau", np.nan))},
        ]
    else:
        test_rows = [
            {"method": "Modified Mann-Kendall (Hamed-Rao)", "p_value": np.nan,
             "z": np.nan, "kendall_tau": np.nan},
            {"method": "Trend-free pre-whitening MK (TFPW-MK)", "p_value": np.nan,
             "z": np.nan, "kendall_tau": np.nan},
        ]
        warnings_out.append("MMK/TFPW-MK not evaluated because the retained observations are not equally spaced.")
    tests = pd.DataFrame(test_rows).set_index("method")
    transformed = pd.DataFrame(
        {"time_numeric": x, "observed": y_clean, "sen_fitted_original": intercept + slope*x},
        index=clean_index,
    )
    return TrendDiagnostics(estimates, tests, transformed, warnings_out, time_unit, alpha)


def _both_tests_significant(diagnostics, alpha=ALPHA_TREND):
    """True only when BOTH Hamed–Rao MMK and Yue–Wang TFPW-MK p-values are < alpha."""
    required = ["Modified Mann-Kendall (Hamed-Rao)", "Trend-free pre-whitening MK (TFPW-MK)"]
    if not all(name in diagnostics.tests.index for name in required):
        return False
    p = pd.to_numeric(diagnostics.tests.loc[required, "p_value"], errors="coerce")
    return bool(len(p) == 2 and p.notna().all() and (p < alpha).all())


# WORKSPACE PATHS & PLOT STYLE CONFIGURATION
# ==============================================================================
WORKSPACE       = os.environ.get("CLIMATOLOGY_WORKSPACE", "/home/administrator/pg_era5_workspace")
DATA_DIR        = os.environ.get("CLIMATOLOGY_DAILY_INPUT_DIR", f"{WORKSPACE}/extracted_csvs")
LOCS_PATH       = f"{WORKSPACE}/sampled_1000_locations.csv"
FFT_PATH        = f"{WORKSPACE}/fft_features_all_locations.csv"  # Generated by Section 2
GEOJSON         = f"{WORKSPACE}/india-composite.geojson"
MOHALI_CSV      = os.environ.get("MOHALI_INPUT_CSV", f"{WORKSPACE}/sas_nagar_1981_2025_ext.csv")
# Legacy auxiliary pollution input setting; the standalone Module 7 has its own input root.
POLLUTION_DATA_DIR = os.environ.get("chand_poll", WORKSPACE)
OLD_DAILY_CACHE = f"{WORKSPACE}/new_run/outputs_1000/_daily_cache"

OUT_1000        = os.environ.get("MOHALI_AUX_OUTPUT_DIR", f"{WORKSPACE}/new_run/module_5_mohali/auxiliary")
OUT             = os.environ.get("MOHALI_OUTPUT_DIR", f"{WORKSPACE}/new_run/module_5_mohali")
PER_LOC_DIR     = f"{OUT}/_per_location"
os.makedirs(OUT_1000, exist_ok=True)
os.makedirs(PER_LOC_DIR, exist_ok=True)

# Standalone plot-style definitions (inlined; no project-local plot_style.py dependency)
SEASON_COLORS = {
    2: "#87CEEB", 3: "#6BAED6", 4: "#4E829C", 5: "#3A6276",
    6: "#274351", 7: "#14242C", 8: "#081014",
}
SEASON_COLOR_LIST = [SEASON_COLORS[k] for k in range(2, 9)]
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("seq_elev", ["skyblue", "darkblue", "black"])
DIVERGENT_CMAP = "RdBu_r"

def trend_norm(values, center=0.0):
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    vmax = np.nanpercentile(np.abs(vals - center), 98) if len(vals) else 1.0
    vmax = max(vmax, 1e-6)
    norm_obj = mpl.colors.TwoSlopeNorm(vmin=center - vmax, vcenter=center, vmax=center + vmax)
    return "RdBu_r", norm_obj, "both", None

SEASON_FEATURES = ["temperature_2m_celsius", "precipitation_mm"]
N_JOBS = max(1, (os.cpu_count() or 2) - 2)
SHOW_PLOTS = os.environ.get("MOHALI_SHOW_PLOTS", "0").strip().lower() in {"1", "true", "yes"}

# ==============================================================================



def _compute_regional_quantiles(data_df, feature_names):
    """
    Computes regional empirical tertiles (33.3rd and 66.7th percentiles).
    """
    quantiles = {}
    for f in feature_names:
        if f in data_df.columns:
            s = data_df[f].dropna()
            quantiles[f] = {
                "p33": float(np.percentile(s, 33.33)),
                "p66": float(np.percentile(s, 66.67)),
                "median": float(np.percentile(s, 50.0)),
            }
    return quantiles


def _assign_physical_regime_label_dynamic(cluster_centroid, feature_names, q_thresholds):
    """
    Strict mechanical tags based solely on Low/Mid/High (tertiles) or No (0).
    Format: "Low Temp - No Rain - High Clouds"
    """
    name_map = {
        "Temp (°C)": "Temp",
        "Rain (mm)": "Rain",
        "Low Clouds (%)": "Clouds",
        "Dew Point (°C)": "Dew Point",
        "Soil Temp(°C)": "Soil Temp",
        "RH (%)": "RH"
    }
    
    tags = []
    for feat, val in zip(feature_names, cluster_centroid):
        clean_name = name_map.get(feat, feat)
        
        # Use "No" strictly for absence variables (rain, clouds) that are effectively zero
        if feat in ["Rain (mm)", "Low Clouds (%)"] and val <= 0.05:
            tags.append(f"No {clean_name}")
        else:
            q = q_thresholds[feat]
            if val <= q["p33"]:
                tags.append(f"Low {clean_name}")
            elif val <= q["p66"]:
                tags.append(f"Mid {clean_name}")
            else:
                tags.append(f"High {clean_name}")
                
    return " - ".join(tags)


def _estimate_dynamic_window(df_for_stats):
    cl = df_for_stats["Cluster"].values
    runs = []
    current_run = 1
    for i in range(1, len(cl)):
        if cl[i] == cl[i-1]:
            current_run += 1
        else:
            runs.append(current_run)
            current_run = 1
    runs.append(current_run)
    median_run = np.median(runs)
    dynamic_w = int(median_run * 4)
    dynamic_w = max(15, min(31, dynamic_w))
    if dynamic_w % 2 == 0:
        dynamic_w += 1
    return dynamic_w


def _discover_chronological_regime_sequence_reference_free(
    df_for_stats, cluster_ids, cluster_physical_names, window, min_segment_days
):
    doy_grid = np.arange(1, 366)
    raw_curves = {}

    for c in cluster_ids:
        daily_frac = (
            df_for_stats.assign(is_c=(df_for_stats["Cluster"] == c).astype(float))
            .groupby("doy")["is_c"]
            .mean()
            .reindex(doy_grid, fill_value=0.0)
            .to_numpy()
        )
        padded = np.concatenate([daily_frac, daily_frac, daily_frac])
        smoothed = pd.Series(padded).rolling(window, center=True, min_periods=1).mean().to_numpy()
        raw_curves[c] = smoothed[365:730]

    # Group highly correlated "sibling" clusters to prevent fragmented seasons
    parent_map = {c: c for c in cluster_ids}
    volume_sorted = sorted(cluster_ids, key=lambda c: np.sum(raw_curves[c]), reverse=True)
    
    kept_roots = []
    for c in volume_sorted:
        merged = False
        for root in kept_roots:
            corr = np.corrcoef(raw_curves[c], raw_curves[root])[0, 1]
            if corr >= 0.70:
                parent_map[c] = root
                merged = True
                break
        if not merged:
            kept_roots.append(c)

    regime_groups = {}
    for c in cluster_ids:
        regime_groups.setdefault(parent_map[c], []).append(c)

    group_roots = sorted(regime_groups.keys())
    norm_curves_group = {}
    peaks_group = {}
    
    for root in group_roots:
        cids = regime_groups[root]
        combined = np.sum([raw_curves[c] for c in cids], axis=0)
        peak = max(0.10, float(np.max(combined)))
        peaks_group[root] = peak
        norm_curves_group[root] = combined / peak

    norm_matrix = np.column_stack([norm_curves_group[r] for r in group_roots])
    seq_labels = [group_roots[idx] for idx in np.argmax(norm_matrix, axis=1)]

    def _get_runs(arr):
        runs = []
        start = 0
        for i in range(1, len(arr)):
            if arr[i] != arr[start]:
                runs.append([arr[start], start + 1, i])
                start = i
        runs.append([arr[start], start + 1, len(arr)])
        return runs

    runs = _get_runs(seq_labels)
    
    while len(runs) > 1:
        lengths = [r[2] - r[1] + 1 for r in runs]
        min_idx = int(np.argmin(lengths))
        if lengths[min_idx] >= min_segment_days:
            break
        
        if min_idx == 0:
            runs[1][1] = runs[0][1]
            runs.pop(0)
        elif min_idx == len(runs) - 1:
            runs[-2][2] = runs[-1][2]
            runs.pop(-1)
        else:
            d0, d1 = runs[min_idx][1] - 1, runs[min_idx][2]
            left_r, right_r = runs[min_idx - 1][0], runs[min_idx + 1][0]
            if np.mean(norm_curves_group[left_r][d0:d1]) >= np.mean(norm_curves_group[right_r][d0:d1]):
                runs[min_idx - 1][2] = runs[min_idx][2]
            else:
                runs[min_idx + 1][1] = runs[min_idx][1]
            runs.pop(min_idx)
            
        collapsed = [runs[0]]
        for r in runs[1:]:
            if r[0] == collapsed[-1][0]:
                collapsed[-1][2] = r[2]
            else:
                collapsed.append(r)
        runs = collapsed

    regime_sequence = []
    for root_dom, s_doy, e_doy in runs:
        cids_in_group = sorted(regime_groups[root_dom])
        primary_c = max(cids_in_group, key=lambda c: np.sum(raw_curves[c]))
        label = cluster_physical_names[primary_c]

        regime_sequence.append({
            "dom_root": root_dom,
            "primary_c": primary_c,
            "cids": cids_in_group,
            "label": label,
            "clim_start": float(s_doy),
            "clim_end": float(e_doy),
            "clim_mid": 0.5 * (s_doy + e_doy),
        })

    return regime_sequence, peaks_group, norm_curves_group


def visualize_clusters_3d_plotly(
    data,
    features,
    timestamp=None,
    marker_size=12,
    alpha=0.6,
    save_as=None,
    show_centroids=True,
    random_state=42,
    include_outliers_in_boundaries=False,
    show_segmentation=True,
    show_3d=False,
    figsize=(23, 21),
    heatmap_ratio=6,
    cbar_ratio=0.05,
    table_ratio=1.5,
    table_ratio_simple=0.4,
    cbar_width_ratio_h=5,
    trend_plot_ratio=2,
    vertical_gap_hm_cbar=0.12,
    vertical_gap_cbar_table=0.15,
    vertical_gap_table_trend=0.10,
    hm_label_size=20,
    hm_tick_size=18,
    suptitle_size=26,
    hm_title_size=22,
    cbar_title_size=18,
    cbar_tick_size=15,
    boundary_label_size=18,
    phase_bubble_size=26,
    table_header_size=14,
    table_cell_size=13,
    trend_suptitle_size=24,
    trend_title_size=18,
    trend_label_size=16,
    trend_tick_size=14,
    trend_legend_size=12,
    trend_marker_size=70,
    trend_line_width=3.0,
    plotly_title_size=22,
    plotly_tickfont_size=14,
    plotly_legend_font_size=14,
    rc_update=None,
    save_dpi=260,
    trend_grid=True,
):
    if isinstance(rc_update, dict) and rc_update:
        plt.rcParams.update(rc_update)

    data = data.copy()
    if not pd.api.types.is_datetime64_any_dtype(data["time"]):
        data["time"] = pd.to_datetime(data["time"])

    # Fallback guard
    if timestamp is not None:
        data = data[data["time"].dt.hour == timestamp].copy()
        if data.empty:
            raise ValueError(f"Requested timestamp hour={timestamp} not present in data.")

    data["year"] = data["time"].dt.year
    data["doy"] = to_365_doy(data["time"]).to_numpy()
    # Preserve Feb 29 as DOY 60; exclude only DOY 366; do not shift later dates.
    data = data.dropna(subset=["doy"]).copy()
    data["doy"] = data["doy"].astype(int)
    data = data.sort_values("time").drop_duplicates(subset=["year", "doy"], keep="first")
    current_time_str = "Daily aggregates (all available hourly observations)"

    def _compute_direct_cluster_boundaries(df, regime_sequence, peaks_group, window):
        df = df.copy()
        years = np.sort(df["year"].unique())
        year0 = years.min()
        df["t"] = (df["year"] - year0) * 365 + df["doy"]
        t_min, t_max = int(df["t"].min()), int(df["t"].max())

        memberships = {}
        
        # FIX FOR StopIteration: Only compute memberships for roots that survived into the final sequence
        for step in regime_sequence:
            root = step["dom_root"]
            if root not in memberships:
                cids = step["cids"]
                pk = peaks_group[root]
                s = pd.Series(0.0, index=np.arange(t_min, t_max + 1))
                mask = df["Cluster"].isin(cids)
                s.loc[df.loc[mask, "t"]] = 1.0
                m_raw = s.rolling(window, center=True, min_periods=1).mean()
                memberships[root] = (m_raw / pk).clip(upper=1.0)

        def find_crossing(dom_root_a, dom_root_b, t_start, t_end):
            t0, t1 = int(max(t_start, t_min)), int(min(t_end, t_max))
            if t1 <= t0: return None
            idx = np.arange(t0, t1 + 1)
            a = memberships[dom_root_a].reindex(idx).to_numpy()
            b = memberships[dom_root_b].reindex(idx).to_numpy()
            diff = np.abs(a - b)
            joint_strength = np.minimum(a, b)
            
            valid = joint_strength >= 0.15
            if not valid.any():
                valid = joint_strength >= 0.05
                if not valid.any():
                    return None
            return int(idx[valid][np.argmin(diff[valid])])

        num_transitions = len(regime_sequence) - 1
        transition_keys = []
        transition_windows = []

        for i in range(num_transitions):
            step_a = regime_sequence[i]
            step_b = regime_sequence[i + 1]
            key_label = f"Segment {i+1} → {i+2}"
            transition_keys.append(key_label)

            clim_cross = step_a["clim_end"]
            w_start = int(max(1, min(step_a["clim_mid"], clim_cross - 40)))
            w_end = int(min(365, max(step_b["clim_mid"], clim_cross + 40)))
            transition_windows.append((w_start, w_end))

        results = {k: [] for k in transition_keys}

        for y in years:
            base = (y - year0) * 365
            prev_doy = 1
            for i in range(num_transitions):
                k = transition_keys[i]
                root_a = regime_sequence[i]["dom_root"]
                root_b = regime_sequence[i + 1]["dom_root"]
                w_start, w_end = transition_windows[i]
                
                eff_start = max(w_start, prev_doy + 8)
                if eff_start >= w_end:
                    eff_start = w_start
                    
                tb = find_crossing(root_a, root_b, base + eff_start, base + w_end)
                if tb is not None:
                    doy = ((tb - 1) % 365) + 1
                    results[k].append({"year": y, "doy": doy})
                    prev_doy = doy

        boundary_stats = {}
        for k, v in results.items():
            if not v:
                boundary_stats[k] = {"mean": np.nan, "std": np.nan, "n": 0}
            else:
                df_res = pd.DataFrame(v)
                boundary_stats[k] = {
                    "mean": df_res["doy"].mean(),
                    "std": df_res["doy"].std(),
                    "n": len(df_res),
                }
        return boundary_stats, results

    def _analyze_trends_unified(raw_data, alpha_thresh=0.05):
        dfs = []
        trend_results = {}
        trend_plots_data = {}
        diagnostics_objects = {}

        for bound_name, records in raw_data.items():
            if not records:
                continue
            df_tmp = pd.DataFrame(records).set_index("year")
            df_tmp.rename(columns={"doy": bound_name}, inplace=True)
            dfs.append(df_tmp)

        if not dfs:
            return None, {}, {}, {}
        annual_df = pd.concat(dfs, axis=1).sort_index()

        for col in annual_df.columns:
            series = annual_df[col].dropna()
            if len(series) < 8:
                trend_results[col] = "N/A (n<8)"
                continue

            try:
                diag = analyze_trends(
                    series.values,
                    time=series.index.values,
                    alpha=alpha_thresh,
                    require_regular_spacing=False,
                )
                diagnostics_objects[col] = diag
            except Exception as exc:
                trend_results[col] = f"N/A ({exc})"
                continue

            sen_slope = float(diag.estimates.loc["sen_slope_original", "estimate"])
            sen_intercept = float(diag.estimates.loc["sen_intercept_original", "estimate"])
            mmk_row = diag.tests.loc["Modified Mann-Kendall (Hamed-Rao)"]
            tfpw_row = diag.tests.loc["Trend-free pre-whitening MK (TFPW-MK)"]
            mmk_p = float(mmk_row["p_value"]) if pd.notna(mmk_row["p_value"]) else np.nan
            tfpw_p = float(tfpw_row["p_value"]) if pd.notna(tfpw_row["p_value"]) else np.nan
            is_sig = bool(np.isfinite(mmk_p) and np.isfinite(tfpw_p) and mmk_p < alpha_thresh and tfpw_p < alpha_thresh)

            if is_sig:
                dr_simple = "Delaying" if sen_slope > 0 else ("Advancing" if sen_slope < 0 else "No net displacement")
                trend_results[col] = (
                    f"{col}: Confirmed trend ({dr_simple})\n"
                    f"Original Sen slope: {sen_slope:.3f} DOY/year\n"
                    f"Hamed-Rao MMK p={mmk_p:.6g}; Yue-Wang TFPW-MK p={tfpw_p:.6g}"
                )
                trend_plots_data[col] = {
                    "df": series.reset_index().rename(columns={col: "doy"}),
                    "sen_slope": sen_slope,
                    "sen_intercept": sen_intercept,
                    "mmk_p": mmk_p,
                    "tfpw_p": tfpw_p,
                    "name": col,
                    "direction": dr_simple,
                }
            else:
                trend_results[col] = (
                    f"No confirmed trend (both tests must have p < {alpha_thresh:.2f})\n"
                    f"Hamed-Rao MMK p={mmk_p:.6g}; Yue-Wang TFPW-MK p={tfpw_p:.6g}"
                )

        return annual_df, trend_results, trend_plots_data, diagnostics_objects

    data_all = data.dropna(subset=features).copy()
    data_clean = data_all.copy()

    for f in features:
        lower, upper = np.percentile(data_clean[f], [5, 95])
        data_clean = data_clean[(data_clean[f] >= lower) & (data_clean[f] <= upper)]

    regional_quantiles = _compute_regional_quantiles(data_clean, features)

    scaler = MinMaxScaler()
    X_scaled_clean = scaler.fit_transform(data_clean[features])

    # Preserve the original k search range (2..10 where feasible), but only
    # evaluate/accept fits for which every cluster contains at least 3% of rows.
    k_vals = list(range(2, min(11, len(data_clean))))
    if len(k_vals) < 3:
        raise ValueError(
            f"Insufficient trimmed daily observations for three candidate k values: {len(data_clean)} rows."
        )
    k_result = select_optimal_k(
        X_scaled_clean,
        k_values=k_vals,
        scale=False,
        random_state=random_state,
        n_init=10,
        max_iter=300,
    )
    optimal_k = k_result["selected_k"]
    if optimal_k is None or k_result.get("model") is None:
        raise RuntimeError(
            "No eligible inertia knee was found under the >3-observation minimum-cluster rule. "
            f"Status={k_result.get('status')}; details={k_result.get('message')}"
        )
    kmeans = k_result["model"]
    clusters_clean = kmeans.labels_.copy()
    data_clean["Cluster"] = clusters_clean
    min_count_required = _cluster_min_size(len(data_clean))
    observed_min = int(np.bincount(clusters_clean, minlength=optimal_k).min())
    print(
        f"[K selection] features={features}; k={optimal_k}; curve={k_result.get('curve')}; "
        f"direction={k_result.get('direction')}; minimum cluster size > {MIN_CLUSTER_SIZE_EXCLUSIVE} "
        f"observations (required n={min_count_required}, observed smallest n={observed_min})."
    )

    default_plotly_palette = [
        "#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
        "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52",
    ]
    palette = default_plotly_palette[:optimal_k]

    lda_eqn_scaled = {}
    data_all["Cluster"] = np.nan
    data_all.loc[data_clean.index, "Cluster"] = data_clean["Cluster"]
    X_all_scaled = scaler.transform(data_all[features])

    if len(np.unique(clusters_clean)) >= 2:
        try:
            lda = LinearDiscriminantAnalysis(solver="svd")
            lda.fit(X_scaled_clean, data_clean["Cluster"].values)
            data_all["Cluster_LDA"] = lda.predict(X_all_scaled)
            mask_outlier = data_all["Cluster"].isna()
            data_all.loc[mask_outlier, "Cluster"] = data_all.loc[mask_outlier, "Cluster_LDA"]
            W, b = lda.coef_, lda.intercept_
            classes = lda.classes_
            for i, cid in enumerate(classes):
                parts = [f"{W[i, j]:+0.2f} * {features[j]}" for j in range(len(features))]
                parts.append(f"{b[i]:+0.2f}")
                lda_eqn_scaled[int(cid)] = " ".join(parts)
        except Exception:
            data_all["Cluster"] = kmeans.predict(X_all_scaled)
    else:
        data_all["Cluster"] = kmeans.predict(X_all_scaled)

    cluster_ids = np.sort([int(c) for c in data_clean["Cluster"].unique() if not np.isnan(c)])

    cluster_physical_names = {}
    cluster_means_dict = {}
    audit_rows = []

    for cid in cluster_ids:
        sub = data_clean.loc[data_clean["Cluster"] == cid, features]
        raw_mean = sub.mean()
        raw_std = sub.std()
        
        cluster_means_dict[cid] = raw_mean
        
        tag = _assign_physical_regime_label_dynamic(raw_mean.values, features, regional_quantiles)
        cluster_physical_names[cid] = tag
        
        row = {
            "Cluster ID": cid,
            "Physical Tag": tag,
            "Count (days)": len(sub),
            "Fraction (%)": round(len(sub) / len(data_clean) * 100.0, 2),
            "Scaled LDA Equation": lda_eqn_scaled.get(int(cid), "—")
        }
        for f in features:
            row[f"{f} Mean"] = round(raw_mean[f], 3)
            row[f"{f} Std"] = round(raw_std[f], 3)
            row[f"{f} Median"] = round(sub[f].median(), 3)
            row[f"{f} Low Tertile (p33)"] = round(regional_quantiles[f]["p33"], 3)
            row[f"{f} High Tertile (p66)"] = round(regional_quantiles[f]["p66"], 3)
            
        audit_rows.append(row)

    df_centroids_audit = pd.DataFrame(audit_rows).set_index("Cluster ID")

    # -------------------------------------------------------------------------
    # DYNAMIC PARAMETERS LOGGING
    # -------------------------------------------------------------------------
    df_for_stats = data_all.copy().dropna(subset=["Cluster"]).astype({"Cluster": int})
    dynamic_window = _estimate_dynamic_window(df_for_stats)
    min_seg_days = max(18, min(30, dynamic_window // 2 + 5))
    
    print("\n" + "=" * 80)
    print(f"DYNAMIC PARAMETER DISCOVERY | {current_time_str}")
    print("=" * 80)
    print(f"  > Optimal Clusters (K) : {optimal_k}")
    print(f"  > Smoothing Window     : {dynamic_window} days")
    print(f"  > Min Segment Size     : {min_seg_days} days")
    print("=" * 80 + "\n")

    if show_segmentation:
        regime_sequence, peaks_group, norm_curves_group = _discover_chronological_regime_sequence_reference_free(
            df_for_stats, cluster_ids, cluster_physical_names, window=dynamic_window, min_segment_days=min_seg_days
        )
        if len(regime_sequence) < 2:
            raise RuntimeError(
                "Reference-free chronological segmentation produced fewer than two regimes; "
                "annual transition boundaries and the seasonal-phase comparison cannot be drawn."
            )

        df_bound = data_all.dropna(subset=["Cluster"]) if include_outliers_in_boundaries else data_clean
        b_stats, raw_boundaries = _compute_direct_cluster_boundaries(
            df_bound, regime_sequence, peaks_group=peaks_group, window=dynamic_window
        )
        annual_regime_table, trend_results, trend_plots_data, diagnostics_objects = _analyze_trends_unified(
            raw_boundaries, alpha_thresh=0.05
        )
        num_trend_plots = len(trend_plots_data)
    else:
        regime_sequence, b_stats, annual_regime_table, trend_plots_data, trend_results, diagnostics_objects = [], {}, None, {}, {}, {}
        num_trend_plots = 0

    pivot = data_all.pivot_table(index="doy", columns="year", values="Cluster", aggfunc="first")
    current_table_ratio = table_ratio if show_segmentation else table_ratio_simple

    main_ratios_hm_table = [heatmap_ratio, cbar_ratio, current_table_ratio]
    fig_main = plt.figure(figsize=figsize)
    outer_gs_main = fig_main.add_gridspec(len(main_ratios_hm_table), 1, height_ratios=main_ratios_hm_table, hspace=0)

    heatmap_total_width_units = 10
    pad_ratio_h = (heatmap_total_width_units - cbar_width_ratio_h) / 2
    cbar_gs_inner = outer_gs_main[1].subgridspec(1, 3, width_ratios=[pad_ratio_h, cbar_width_ratio_h, pad_ratio_h], wspace=0.0)

    ax_heat = fig_main.add_subplot(outer_gs_main[0])
    ax_cbar = fig_main.add_subplot(cbar_gs_inner[0, 1])
    ax_table = fig_main.add_subplot(outer_gs_main[2])

    fig_main.suptitle("Data-Driven Dynamic Climate Regimes — Daily Aggregates", fontsize=suptitle_size, y=0.995)
    fig_main.subplots_adjust(top=0.95, bottom=0.05, left=0.06, right=0.96, hspace=0)

    pos_heat = ax_heat.get_position()
    pos_cbar = ax_cbar.get_position()
    cbar_top_y = pos_heat.y0 - vertical_gap_hm_cbar
    ax_cbar.set_position([pos_cbar.x0, cbar_top_y - pos_cbar.height, pos_cbar.width, pos_cbar.height])

    pos_cbar_new = ax_cbar.get_position()
    pos_table = ax_table.get_position()
    table_top_y = pos_cbar_new.y0 - vertical_gap_cbar_table
    ax_table.set_position([pos_table.x0, table_top_y - pos_table.height, pos_table.width, pos_table.height])

    cmap = ListedColormap(palette)
    hm = sns.heatmap(pivot, cmap=cmap, vmin=-0.5, vmax=optimal_k - 0.5, cbar=False, ax=ax_heat)

    cbar = fig_main.colorbar(hm.collections[0], cax=ax_cbar, orientation="horizontal", ticks=np.arange(optimal_k), format="%d")
    cbar.ax.tick_params(labelsize=cbar_tick_size)
    ax_cbar.set_title("Physical Cluster ID", fontsize=cbar_title_size)

    ax_heat.tick_params(axis="both", labelsize=hm_tick_size)
    ax_heat.set_ylabel("Day of Year", fontsize=hm_label_size)
    ax_heat.set_xlabel("Year", fontsize=hm_label_size)

    all_years = pivot.columns.values
    visible_years = all_years[::2]
    visible_ticks = np.arange(len(all_years))[::2] + 0.5
    ax_heat.set_xticks(visible_ticks)
    ax_heat.set_xticklabels(visible_years, rotation=45, ha="right", fontsize=hm_tick_size)

    if show_segmentation:
        feat_str = " + ".join([str(f) for f in features])
        hm_title = f"Harmonized Daily Dynamic Regimes ({feat_str}) [K={optimal_k} | {dynamic_window}d Smooth]"

        boundary_keys = list(b_stats.keys())
        mean_boundaries = []
        for idx_k, k in enumerate(boundary_keys):
            val = b_stats[k]["mean"]
            if np.isnan(val):
                val = regime_sequence[idx_k]["clim_end"]
            mean_boundaries.append(float(val))
        
        def get_date_str(doy):
            try:
                return (pd.Timestamp("2023-01-01") + pd.Timedelta(days=int(doy) - 1)).strftime("%b %d")
            except Exception:
                return ""

        for idx_b, b_doy in enumerate(mean_boundaries):
            ax_heat.axhline(b_doy, color="darkred", linestyle="--", lw=2.5, alpha=0.9)
            ax_heat.text(
                pivot.shape[1] + 0.5, b_doy,
                f" Segment {idx_b+1} → {idx_b+2} (~{int(b_doy)} | {get_date_str(b_doy)})",
                color="darkred", va="center", fontsize=boundary_label_size, fontweight="bold",
            )

        segment_edges = [1.0] + mean_boundaries + [365.0]
        center_x = pivot.shape[1] / 2
        for seg_idx in range(len(segment_edges) - 1):
            y_mid = (segment_edges[seg_idx] + segment_edges[seg_idx + 1]) / 2.0
            ax_heat.text(
                center_x, y_mid, str(seg_idx + 1), color="black", ha="center", va="center",
                fontsize=phase_bubble_size, fontweight="bold",
                bbox=dict(boxstyle="circle,pad=0.45", fc="white", ec="black", alpha=0.85),
            )

        custom_ticks = sorted(list(set([1] + [int(b) for b in mean_boundaries] + [365])))
        ax_heat.set_yticks(custom_ticks)
        ax_heat.set_yticklabels(custom_ticks, rotation=0, fontsize=hm_tick_size)
    else:
        hm_title = f"Cluster Calendar Heatmap ({current_time_str})"

    ax_heat.set_title(hm_title, fontsize=hm_title_size)

    ax_table.axis("off")
    max_lines = 1
    if show_segmentation:
        cols = ["Segment #", "Regime Physical Tag", "Cluster ID (* = Primary)\n(Raw %, Group Norm)", "LDA Scaled Hyperplane", "Mean Interval (DOY)", "Closing Boundary Trend (i → i+1)"]
        rows = []

        # Find absolute extremes to strictly tag Core Seasons
        winter_cids = []
        monsoon_cids = []
        
        thermal_key = next((k for k in ["Temp (°C)", "Soil Temp(°C)"] if k in features), None)
        if thermal_key:
            min_temp = min(cluster_means_dict[c][thermal_key] for c in cluster_ids)
            winter_cids = [c for c in cluster_ids if cluster_means_dict[c][thermal_key] == min_temp]
            
        # Monsoon depends SOLELY on Rain presence
        if "Rain (mm)" in features:
            max_rain = max(cluster_means_dict[c]["Rain (mm)"] for c in cluster_ids)
            if max_rain > 0.05: 
                monsoon_cids = [c for c in cluster_ids if cluster_means_dict[c]["Rain (mm)"] == max_rain]
        elif next((k for k in ["Dew Point (°C)", "RH (%)"] if k in features), None): 
            m_key = next((k for k in ["Dew Point (°C)", "RH (%)"] if k in features), None)
            max_moist = max(cluster_means_dict[c][m_key] for c in cluster_ids)
            monsoon_cids = [c for c in cluster_ids if cluster_means_dict[c][m_key] == max_moist]

        segment_edges = [1.0] + mean_boundaries + [365.0]
        
        # Identify exactly one Core Summer segment: the segment with the highest
        # cluster-frequency-weighted thermal mean, using the original method.
        core_summer_seg_idx = -1
        if thermal_key:
            seg_weighted_temps = []
            for seg_i in range(len(segment_edges) - 1):
                s_doy = segment_edges[seg_i]
                e_doy = segment_edges[seg_i + 1]
                sub_seg = data_all.loc[(data_all["doy"] >= s_doy) & (data_all["doy"] <= e_doy), "Cluster"].dropna()
                if len(sub_seg) > 0:
                    counts = sub_seg.value_counts(normalize=True)
                    w_temp = sum(counts.get(c, 0) * cluster_means_dict[c][thermal_key] for c in counts.index)
                else:
                    w_temp = -np.inf
                seg_weighted_temps.append(float(w_temp))
            finite_temp = [i for i, val in enumerate(seg_weighted_temps) if np.isfinite(val)]
            if finite_temp:
                best_temp = max(seg_weighted_temps[i] for i in finite_temp)
                best_temp_idx = [i for i in finite_temp if np.isclose(seg_weighted_temps[i], best_temp)]
                # Do not arbitrarily break a tie: leave Core Summer unidentified.
                if len(best_temp_idx) == 1:
                    core_summer_seg_idx = best_temp_idx[0]

        # Identify exactly one Core Monsoon segment. The candidate must contain
        # the cluster(s) with the largest trimmed-sample mean rainfall; repeated
        # appearances are resolved by segment-weighted rainfall. Ties remain untagged.
        core_monsoon_seg_idx = -1
        if monsoon_cids and "Rain (mm)" in features:
            candidate_scores = {}
            for seg_i in range(len(segment_edges) - 1):
                s_doy = segment_edges[seg_i]
                e_doy = segment_edges[seg_i + 1]
                sub = data_all.loc[
                    data_all["doy"].between(s_doy, e_doy), ["Cluster", "Rain (mm)"]
                ].dropna()
                if sub.empty or not sub["Cluster"].isin(monsoon_cids).any():
                    continue
                counts = sub["Cluster"].value_counts(normalize=True)
                score = float(sum(
                    counts.get(int(cid), 0.0) * cluster_means_dict[int(cid)]["Rain (mm)"]
                    for cid in counts.index
                ))
                candidate_scores[seg_i] = score
            if candidate_scores:
                best_rain = max(candidate_scores.values())
                best_rain_idx = [i for i, value in candidate_scores.items() if np.isclose(value, best_rain)]
                if len(best_rain_idx) == 1:
                    core_monsoon_seg_idx = best_rain_idx[0]

        for seg_i in range(len(segment_edges) - 1):
            seg_num = seg_i + 1
            step_info = regime_sequence[seg_i]
            primary_c = step_info["primary_c"]
            root_dom = step_info["dom_root"]
            cids = step_info["cids"]
            regime_name = step_info["label"]
            
            s_doy = segment_edges[seg_i]
            e_doy = segment_edges[seg_i + 1]
            interval_str = f"DOY {s_doy:.0f} – {e_doy:.0f}"

            # Append Core Season unambiguous tags
            special_tags = []
            if primary_c in winter_cids:
                special_tags.append("Core Winter")
            if seg_i == core_summer_seg_idx:
                special_tags.append("Core Summer")
            
            # If the unified group contains the peak rain cluster, it is the monsoon
            if seg_i == core_monsoon_seg_idx:
                special_tags.append("Core Monsoon")
                
            if special_tags:
                regime_name = f"{regime_name}\n[{', '.join(special_tags)}]"

            sub_seg = data_all.loc[(data_all["doy"] >= s_doy) & (data_all["doy"] <= e_doy), "Cluster"]
            counts = sub_seg.value_counts(normalize=True)

            cid_strs = []
            eqs = []
            
            group_norm_val = np.mean(norm_curves_group[root_dom][int(s_doy)-1:int(e_doy)])
            
            for c in cids:
                raw_pct = counts.get(c, 0) * 100
                marker = "*" if c == primary_c else ""
                cid_strs.append(f"{int(c)}{marker} (Raw: {raw_pct:.0f}%, Grp Norm: {group_norm_val:.2f})")
                eqs.append(f"C{int(c)}: {lda_eqn_scaled.get(int(c), '—')}")

            cid_str = "\n".join(cid_strs)
            eq = "\n".join(eqs)

            if seg_i < len(boundary_keys):
                trend_str = trend_results.get(boundary_keys[seg_i], "No Sig. Trend")
                if "No confirmed trend" in trend_str:
                    trend_str = f"Segment {seg_num} → {seg_num+1}: No confirmed trend (both p >= 0.05 or unavailable)"
            else:
                trend_str = "— (Annual Cycle End)"

            max_lines = max(max_lines, str(eq).count("\n") + 1, trend_str.count("\n") + 1, cid_str.count("\n") + 1)
            rows.append([seg_num, regime_name, cid_str, eq, interval_str, trend_str])

        tbl = ax_table.table(cellText=rows, colLabels=cols, loc="center", cellLoc="left")
        tbl.auto_set_column_width(col=list(range(len(cols))))
    else:
        cols = ["Cluster", "Physical Tag", "LDA (scaled) Equation"]
        rows = [[str(cid), cluster_physical_names.get(cid, "—"), lda_eqn_scaled.get(int(cid), "—")] for cid in cluster_ids]
        tbl = ax_table.table(cellText=rows, colLabels=cols, loc="center", cellLoc="left")
        tbl.auto_set_column_width(col=[0, 1, 2])

    tbl.auto_set_font_size(False)
    for (row_idx, _), cell in tbl.get_celld().items():
        if row_idx == 0:
            cell.set_text_props(fontweight="bold", fontsize=table_header_size)
        else:
            cell.set_text_props(fontsize=table_cell_size)
    tbl.scale(1.0, (1.6 + max_lines * 0.5) * (table_cell_size / 10.0))

    if num_trend_plots > 0:
        num_cols = 2
        num_rows = int(np.ceil(num_trend_plots / num_cols))
        fig_trends = plt.figure(figsize=(18, trend_plot_ratio * 2.5 * num_rows))
        fig_trends.subplots_adjust(top=1 - vertical_gap_table_trend, hspace=0.9)
        fig_trends.suptitle(
            f"Daily-Regime Boundary Trend Diagnostics: Original Sen Slope, MMK & TFPW-MK (α=0.05)",
            fontsize=trend_suptitle_size, y=0.98,
        )
        trend_gs = fig_trends.add_gridspec(num_rows, num_cols, wspace=0.35, hspace=0.9)

        for i, (key, plot_data) in enumerate(trend_plots_data.items()):
            ax = fig_trends.add_subplot(trend_gs[i // num_cols, i % num_cols])
            dfp = plot_data["df"]
            slope = plot_data["sen_slope"]
            intercept = plot_data["sen_intercept"]
            direction = plot_data["direction"]

            ax.scatter(dfp["year"], dfp["doy"], color="crimson", marker="o", s=trend_marker_size, alpha=0.75, label="Boundary DOY")
            x_line = np.array([dfp["year"].min(), dfp["year"].max()])
            y_line = slope * x_line + intercept
            line_color = "darkred" if slope > 0 else "darkgreen"

            legend_label = (
                f"Sen Slope: {slope:.3f} d/yr\n"
                f"MMK p={plot_data['mmk_p']}, TFPW p={plot_data['tfpw_p']} ({direction})"
            )
            ax.plot(x_line, y_line, color=line_color, linestyle="-", linewidth=trend_line_width, label=legend_label)
            ax.set_title(plot_data["name"], fontsize=trend_title_size, fontweight="bold")
            ax.set_xlabel("Year", fontsize=trend_label_size)
            ax.set_ylabel("DOY", fontsize=trend_label_size)
            ax.tick_params(labelsize=trend_tick_size)
            if trend_grid:
                ax.grid(True, linestyle="--", alpha=0.45)
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.65), fontsize=trend_legend_size, fancybox=True, shadow=True)

    if save_as:
        base_name = save_as[:-4] if save_as.endswith((".png", ".jpg")) else save_as
        fig_main.savefig(f"{base_name}_heatmap_table.png", bbox_inches="tight", dpi=save_dpi)
        if num_trend_plots > 0:
            fig_trends.savefig(f"{base_name}_trends.png", bbox_inches="tight", dpi=save_dpi)
        df_centroids_audit.to_csv(f"{base_name}_cluster_centroids_audit.csv")

    if SHOW_PLOTS:
        plt.show()
    plt.close(fig_main)
    if num_trend_plots > 0:
        plt.close(fig_trends)
    return {
        "boundaries": b_stats,
        "annual_table": annual_regime_table,
        "lda_equations_scaled": lda_eqn_scaled,
        "physical_descriptors": cluster_physical_names,
        "centroid_audit": df_centroids_audit,
        "regional_quantiles": regional_quantiles,
        "trend_diagnostics": diagnostics_objects,
        "optimal_k": int(optimal_k),
        "k_selection_diagnostics": k_result["diagnostics"].copy(),
        "knee_curve": k_result.get("curve"),
        "knee_direction": k_result.get("direction"),
        "knee_status": k_result.get("status"),
        "core_summer_segment_index": int(core_summer_seg_idx) if core_summer_seg_idx >= 0 else None,
        "core_monsoon_segment_index": int(core_monsoon_seg_idx) if core_monsoon_seg_idx >= 0 else None,
    }


# ---------------- Mohali Section 1.2 ----------------


# ==============================================================================
# Run Mohali Three-Space Comparison on DAILY AGGREGATES (1981–2025)
# ==============================================================================
if KneeLocator is None or find_shape is None:
    raise ImportError(
        "Mohali K selection requires the 'kneed' package. Install it in the active environment: "
        "pip install kneed"
    )

if os.path.exists(MOHALI_CSV):
    raw_mohali = pd.read_csv(MOHALI_CSV, skiprows=3)
    if "time" not in raw_mohali.columns:
        raise KeyError(f"Mohali input {MOHALI_CSV} has no 'time' column")

    # Source timestamps are already IST. Parse and use them as supplied; do not add,
    # subtract, localize, convert or otherwise shift a timezone offset.
    raw_mohali["time"] = (
        pd.to_datetime(raw_mohali["time"], unit="s", errors="coerce")
        if pd.api.types.is_numeric_dtype(raw_mohali["time"])
        else pd.to_datetime(raw_mohali["time"], errors="coerce")
    )
    raw_mohali = raw_mohali.dropna(subset=["time"]).copy()
    raw_mohali = raw_mohali.loc[
        raw_mohali["time"].dt.year.between(1981, 2025)
    ].reset_index(drop=True)

    if "rain (mm)" not in raw_mohali.columns and "precipitation (mm)" in raw_mohali.columns:
        raw_mohali = raw_mohali.rename(columns={"precipitation (mm)": "rain (mm)"})

    mohali_hourly = raw_mohali.rename(columns={
        "temperature_2m (°C)": "Temp (°C)",
        "relative_humidity_2m (%)": "RH (%)",
        "dew_point_2m (°C)": "Dew Point (°C)",
        "rain (mm)": "Rain (mm)",
        "cloud_cover_low (%)": "Low Clouds (%)",
        "soil_temperature_0_to_7cm (°C)": "Soil Temp(°C)",
    }).sort_values("time")

    # Keep the three prespecified, comparable feature spaces. All meteorological
    # state variables are daily means; precipitation is accumulated over each day.
    FEATURE_SPACES = {
        "A_temp_rain": ["Temp (°C)", "Rain (mm)"],
        "B_temp_lowcloud_rain": ["Temp (°C)", "Low Clouds (%)", "Rain (mm)"],
        "C_dewpoint_rain_soiltemp": ["Dew Point (°C)", "Rain (mm)", "Soil Temp(°C)"],
    }
    required_mohali_cols = sorted(
        {c for cols in FEATURE_SPACES.values() for c in cols}
        | {"time", "Temp (°C)", "Rain (mm)"}
    )
    missing_mohali_cols = [c for c in required_mohali_cols if c not in mohali_hourly.columns]
    if missing_mohali_cols:
        raise KeyError(
            "Mohali input is missing columns required by the three supplied feature "
            f"spaces: {missing_mohali_cols}"
        )

    for col in sorted(set(required_mohali_cols) - {"time"}):
        mohali_hourly[col] = pd.to_numeric(
            mohali_hourly[col], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    # Resampling is calendar-day based on the timestamp values as supplied (IST).
    # min_count=1 prevents an all-missing precipitation day from becoming a false 0.
    daily_aggregation = {
        "Temp (°C)": "mean",
        "Rain (mm)": lambda values: values.sum(min_count=1),
        "Low Clouds (%)": "mean",
        "Dew Point (°C)": "mean",
        "Soil Temp(°C)": "mean",
    }
    daily_indexed = mohali_hourly.set_index("time").sort_index()
    mohali = daily_indexed.resample("D").agg(daily_aggregation).reset_index()
    daily_counts = daily_indexed["Temp (°C)"].resample("D").count().rename("hourly_temp_observations")
    mohali = mohali.merge(daily_counts.reset_index(), on="time", how="left")
    mohali["time"] = pd.to_datetime(mohali["time"], errors="coerce")
    mohali = mohali.dropna(subset=["time"]).copy()
    mohali = mohali.loc[mohali["time"].dt.year.between(1981, 2025)].reset_index(drop=True)

    print(
        f"Mohali daily aggregates: {len(mohali):,} calendar-day rows "
        f"({mohali['time'].min()} -> {mohali['time'].max()}); "
        f"source hourly rows={len(mohali_hourly):,}."
    )
    print(
        "[Mohali daily aggregation] State variables = daily means; "
        "precipitation = daily sum; source time interpreted as IST; "
        "DOY rule = retain literal Feb 29 (DOY 60), exclude only DOY 366, "
        "do not shift March onward."
    )

    # Empirical air/soil-temperature redundancy check is calculated from daily means.
    valid_ts = mohali[["Temp (°C)", "Soil Temp(°C)"]].dropna()
    if len(valid_ts) >= 2:
        pearson_r = valid_ts["Temp (°C)"].corr(
            valid_ts["Soil Temp(°C)"], method="pearson"
        )
        spearman_r = valid_ts["Temp (°C)"].corr(
            valid_ts["Soil Temp(°C)"], method="spearman"
        )
        print(
            "[Daily redundancy audit] Air Temp vs. Soil Temp (0–7 cm): "
            f"Pearson r={pearson_r:.4f}; Spearman rho={spearman_r:.4f}"
        )
    else:
        print(
            "[Daily redundancy audit] Too few paired daily Temp/Soil Temp "
            "observations to calculate correlation."
        )

    # This is one daily comparison across three feature spaces. The same dates are
    # used in every space: complete cases across the union of all five variables.
    all_space_features = sorted({c for cols in FEATURE_SPACES.values() for c in cols})
    mohali_analysis = mohali.dropna(subset=all_space_features).copy()
    if mohali_analysis.empty:
        raise ValueError("No common complete daily records remain across the three feature spaces")
    mohali_analysis = mohali_analysis.sort_values("time").reset_index(drop=True)
    mohali_analysis.to_csv(f"{OUT}/fig3_mohali_daily_aggregates_common_sample.csv", index=False)
    print(
        f"[Mohali common-sample audit] {len(mohali_analysis):,} daily rows shared by all three spaces; "
        f"{mohali_analysis['time'].min()} -> {mohali_analysis['time'].max()}."
    )
    MEAN_DATES = None  # No fixed calendar priors.
    mohali_results_by_space = {}
    comparison_rows = []

    for key, feats in FEATURE_SPACES.items():
        print(f"\n{'=' * 25} Mohali daily aggregate | {key}: {feats} {'=' * 25}")
        print(
            "[Mohali] Trend assessment: original-series Sen's slope; "
            "Hamed-Rao MMK and Yue-Wang TFPW-MK; a trend is confirmed only "
            "when both p-values are < 0.05. Bootstrap CI disabled."
        )
        out_prefix = f"{OUT}/fig3_mohali_{key}_DailyAgg"
        result = visualize_clusters_3d_plotly(
            data=mohali_analysis.copy(),
            features=feats,
            timestamp=None,
            show_3d=False,
            save_as=out_prefix,
            save_dpi=260,
        )
        mohali_results_by_space[key] = result

        table = result.get("annual_table")
        if table is not None:
            table.to_csv(f"{out_prefix}_annual_boundaries.csv")

        diagnostics = result.get("k_selection_diagnostics")
        if isinstance(diagnostics, pd.DataFrame) and not diagnostics.empty:
            diagnostics.to_csv(f"{out_prefix}_k_selection_diagnostics.csv", index=False)

        comparison_rows.append({
            "feature_space_id": key,
            "features": " + ".join(feats),
            "n_daily_rows_with_complete_features": int(mohali_analysis.dropna(subset=feats).shape[0]),
            "selected_k": result.get("optimal_k"),
            "knee_curve": result.get("knee_curve"),
            "knee_direction": result.get("knee_direction"),
            "knee_status": result.get("knee_status"),
        })

    # Three-panel composite of the daily-aggregate results (one panel per space).
    fig, axes = plt.subplots(1, 3, figsize=(27, 9), squeeze=False)
    axes = axes.ravel()
    for ax, (key, feats) in zip(axes, FEATURE_SPACES.items()):
        img_path = f"{OUT}/fig3_mohali_{key}_DailyAgg_heatmap_table.png"
        if not os.path.exists(img_path):
            ax.text(
                0.5, 0.5, f"Output not found:\n{os.path.basename(img_path)}",
                ha="center", va="center", transform=ax.transAxes,
            )
            ax.set_axis_off()
            continue
        with Image.open(img_path) as panel_image:
            panel_image = panel_image.convert("RGB")
            panel_image.thumbnail((1800, 1500), Image.Resampling.LANCZOS)
            ax.imshow(np.asarray(panel_image))
        ax.set_title(
            f"{key}: " + " + ".join(feats),
            fontsize=14,
            fontweight="bold",
        )
        ax.axis("off")

    fig.suptitle(
        "Mohali (S.A.S. Nagar), 1981–2025: daily-aggregate seasonal phases "
        "in three supplied feature spaces",
        fontsize=18,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    composite_out = f"{OUT}/fig3_mohali_three_feature_spaces_DailyAgg.png"
    plt.savefig(composite_out, dpi=150, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)
    print(f"[Mohali] Saved daily-aggregate three-space composite: {composite_out}")

    comparison_summary = pd.DataFrame(comparison_rows)
    comparison_summary.to_csv(
        f"{OUT}/fig3_mohali_three_feature_spaces_DailyAgg_summary.csv",
        index=False,
    )
    print(
        f"[Mohali] Saved daily-aggregate feature-space summary with "
        f"{len(comparison_summary)} candidate spaces."
    )
else:
    raise FileNotFoundError(
        f"Mohali source file not found: {MOHALI_CSV}. Set CLIMATOLOGY_WORKSPACE "
        "or update MOHALI_CSV before running this standalone script."
    )