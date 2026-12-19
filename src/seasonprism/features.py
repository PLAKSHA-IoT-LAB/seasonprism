"""Which variable combinations make the best seasonal clustering? (manuscript Module 1)

    scores = score_feature_spaces(profile)                     # one location
    table  = rank_feature_spaces([scores_loc1, scores_loc2])    # many locations, equal weight
    deps   = pairwise_dependence(profile)                       # Spearman + dCor per variable pair
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .seasons import circular_smooth

__all__ = ["score_feature_spaces", "rank_feature_spaces", "pairwise_dependence",
           "summarise_dependence", "distance_correlation"]


def _metric_minmax(values: pd.Series, higher_is_better: bool) -> pd.Series:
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


def score_feature_spaces(profile, variables=None, *, name="location", k_values=range(2, 9),
                         min_cluster_size=4, min_size=2, smooth_days=7):
    """Silhouette / CH / DB for every variable combination x k on one 365-row profile.

    Within this location: Silhouette and CH min-max scaled (higher better), DB min-max
    scaled and inverted; ``composite_score`` is their equal-weight mean. k solutions with
    a cluster smaller than ``min_cluster_size`` are ineligible.
    """
    variables = list(variables) if variables is not None else list(profile.select_dtypes(include=[np.number]).columns)
    spaces = [(" + ".join(c), c) for size in range(min_size, len(variables) + 1)
              for c in itertools.combinations(variables, size)]
    rows: list[dict] = []
    for space_name, combo in spaces:
        raw = profile[list(combo)].to_numpy(dtype=float)
        smoothed = np.column_stack([circular_smooth(raw[:, j], smooth_days) for j in range(raw.shape[1])])
        if not np.isfinite(smoothed).all():
            continue
        X = StandardScaler().fit_transform(smoothed)
        if np.all(np.nanstd(X, axis=0) < 1e-12):
            continue
        distances = cdist(X, X, metric="euclidean")
        for k in k_values:
            row = {"location": name, "feature_space": space_name, "n_variables": len(combo), "k": int(k),
                   "silhouette": np.nan, "calinski_harabasz": np.nan, "davies_bouldin": np.nan,
                   "smallest_cluster_n": np.nan, "eligible": False}
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    labels = KMeans(n_clusters=int(k), random_state=42, n_init=10, max_iter=300,
                                    algorithm="lloyd").fit_predict(X)
                counts = np.bincount(labels, minlength=int(k))
                row["smallest_cluster_n"] = int(counts.min())
                if len(np.unique(labels)) == int(k) and counts.min() >= min_cluster_size:
                    row["silhouette"] = float(silhouette_score(distances, labels, metric="precomputed"))
                    row["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
                    row["davies_bouldin"] = float(davies_bouldin_score(X, labels))
                    row["eligible"] = True
            except Exception:
                pass  # one failing space/k must not stop the audit
            rows.append(row)

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    metrics = ["silhouette", "calinski_harabasz", "davies_bouldin"]
    eligible = result["eligible"] & result[metrics].apply(lambda c: np.isfinite(pd.to_numeric(c, errors="coerce"))).all(axis=1)
    idx = result.index[eligible]
    for col in ("silhouette_minmax", "ch_minmax", "db_inverse_minmax", "composite_score"):
        result[col] = np.nan
    if len(idx):
        result.loc[idx, "silhouette_minmax"] = _metric_minmax(result.loc[idx, "silhouette"], True)
        result.loc[idx, "ch_minmax"] = _metric_minmax(result.loc[idx, "calinski_harabasz"], True)
        result.loc[idx, "db_inverse_minmax"] = _metric_minmax(result.loc[idx, "davies_bouldin"], False)
        result.loc[idx, "composite_score"] = result.loc[idx, ["silhouette_minmax", "ch_minmax", "db_inverse_minmax"]].mean(axis=1)
    return result


def rank_feature_spaces(location_scores, sample_size=None):
    """Average eligible k within each location-space, then across locations (equal weight)."""
    usable = [f for f in location_scores if f is not None and not f.empty]
    if not usable:
        raise RuntimeError("No location produced any feature-space/K score")
    d = pd.concat(usable, ignore_index=True)
    d = d.loc[d["composite_score"].notna()].copy()
    if d.empty:
        raise RuntimeError("No eligible K solutions survived the cluster-size guard")
    by_loc = d.groupby(["location", "feature_space", "n_variables"], as_index=False).agg(
        location_composite_score=("composite_score", "mean"),
        location_silhouette_minmax=("silhouette_minmax", "mean"),
        location_ch_minmax=("ch_minmax", "mean"),
        location_db_inverse_minmax=("db_inverse_minmax", "mean"),
        location_silhouette=("silhouette", "mean"),
        location_ch=("calinski_harabasz", "mean"),
        location_db=("davies_bouldin", "mean"),
        eligible_k_count=("k", "nunique"),
    )
    ranked = by_loc.groupby(["feature_space", "n_variables"], as_index=False).agg(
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
    n = int(sample_size) if sample_size else len(usable)
    ranked["sample_size_requested"] = n
    ranked["location_coverage_pct"] = 100.0 * ranked["n_locations_scored"] / n
    ranked = ranked.sort_values(["mean_composite_score", "feature_space"], ascending=[False, True]).reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    return ranked


def _centered(values):
    x = np.asarray(values, dtype=float).reshape(-1)
    if x.size < 3 or not np.isfinite(x).all():
        raise ValueError("Distance correlation requires >=3 finite paired observations")
    d = np.abs(x[:, None] - x[None, :])
    return d - d.mean(axis=1, keepdims=True) - d.mean(axis=0, keepdims=True) + float(d.mean())


def _dcor_centered(a, b):
    dcov2 = float(np.mean(a * b))
    denom = float(np.sqrt(float(np.mean(a * a)) * float(np.mean(b * b))))
    if not np.isfinite(denom) or denom <= np.finfo(float).eps:
        return np.nan
    return float(np.sqrt(min(1.0, max(0.0, dcov2) / denom)))


def distance_correlation(x, y):
    """Biased sample distance correlation (no dcor dependency)."""
    return _dcor_centered(_centered(x), _centered(y))


def pairwise_dependence(profile, variables=None, *, name="location", smooth_days=7):
    """Spearman rho and dCor for every variable pair across the smoothed 365 DOYs (descriptive)."""
    variables = list(variables) if variables is not None else list(profile.select_dtypes(include=[np.number]).columns)
    cols = ["location", "variable_1", "variable_2", "spearman_rho", "distance_correlation"]
    if len(variables) < 2:
        return pd.DataFrame(columns=cols)
    values = np.column_stack([circular_smooth(profile[c].to_numpy(dtype=float), smooth_days) for c in variables])
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite smoothed profile values for {name}")
    centred = [_centered(values[:, i]) for i in range(len(variables))]
    eps = np.finfo(float).eps
    rows = []
    for i, j in itertools.combinations(range(len(variables)), 2):
        x, y = values[:, i], values[:, j]
        rho = np.nan
        if np.std(x) > eps and np.std(y) > eps:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rho = float(spearmanr(x, y).statistic)
        rows.append(dict(zip(cols, [name, variables[i], variables[j], rho, _dcor_centered(centred[i], centred[j])])))
    return pd.DataFrame(rows)


def summarise_dependence(location_frames):
    """Equal-location-weight summary of ``pairwise_dependence`` outputs."""
    d = pd.concat([f for f in location_frames if f is not None and not f.empty], ignore_index=True)
    q = lambda p: (lambda s: s.quantile(p))  # noqa: E731
    return d.groupby(["variable_1", "variable_2"], as_index=False).agg(
        mean_spearman_rho=("spearman_rho", "mean"),
        median_spearman_rho=("spearman_rho", "median"),
        spearman_q25=("spearman_rho", q(0.25)),
        spearman_q75=("spearman_rho", q(0.75)),
        mean_absolute_spearman=("spearman_rho", lambda s: s.abs().mean()),
        median_distance_correlation=("distance_correlation", "median"),
        mean_distance_correlation=("distance_correlation", "mean"),
        dcor_q25=("distance_correlation", q(0.25)),
        dcor_q75=("distance_correlation", q(0.75)),
        n_locations_spearman=("spearman_rho", "count"),
        n_locations_dcor=("distance_correlation", "count"),
    ).sort_values(["variable_1", "variable_2"]).reset_index(drop=True)
