"""How far apart can two sites be before their year-to-year anomalies stop co-varying? (Module 6)

    resid  = detrend(annual)                       # rows = sites, columns = years, complete
    pairs  = pairwise_dcor_vs_distance(resid, lat, lon)
    curve  = correlogram(pairs)                    # 50-km bins
    r_crit = critical_radius(curve, null_threshold(annual.shape[1]))
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .features import _centered, _dcor_centered, distance_correlation
from .trends import sen_intercept, sen_slope

__all__ = ["haversine_km", "detrend", "null_threshold", "pairwise_dcor_vs_distance",
           "correlogram", "critical_radius"]

EARTH_R_KM = 6371.0088
DIST_BINS_KM = np.arange(0, 2001, 50, dtype=float)


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorised great-circle distance in kilometres."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2
    return 2.0 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def detrend(annual: pd.DataFrame) -> pd.DataFrame:
    """Remove each row's exact Sen line (median intercept) regardless of significance.

    Columns must be strictly increasing numeric years and the matrix complete.
    """
    if annual.empty:
        return annual.copy()
    years = pd.to_numeric(pd.Index(annual.columns), errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(years).all() or np.any(np.diff(years) <= 0):
        raise ValueError("Columns must be strictly increasing numeric years.")
    values = annual.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Sen detrending expects a complete finite annual matrix.")
    out = np.empty_like(values)
    for r, row in enumerate(values):
        slope = sen_slope(years, row)
        out[r] = row - (sen_intercept(years, row, slope) + slope * years)
    return pd.DataFrame(out, index=annual.index, columns=annual.columns)


def null_threshold(n_years: int, percentile=95, draws=2000, seed=0) -> float:
    """Percentile of dCor between independent standard-normal series of length ``n_years``."""
    if n_years < 2:
        raise ValueError("At least two annual observations are required for a dcor null threshold.")
    rng = np.random.default_rng(seed)
    null = np.empty(int(draws))
    for i in range(int(draws)):
        x = rng.standard_normal(n_years)
        y = rng.standard_normal(n_years)
        null[i] = distance_correlation(x, y)
    return float(np.percentile(null, percentile))


def _sample_pairs(n: int, max_pairs, seed: int):
    if n < 2:
        return []
    if max_pairs is None or n * (n - 1) // 2 <= max_pairs:
        return list(combinations(range(n), 2))
    rng = np.random.default_rng(seed)
    selected = set()
    while len(selected) < int(max_pairs):
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n - 1))
        if j >= i:
            j += 1
        selected.add((min(i, j), max(i, j)))
    return sorted(selected)


def pairwise_dcor_vs_distance(series: pd.DataFrame, lat, lon, max_pairs=None, seed=42) -> pd.DataFrame:
    """Distance and biased dCor for every site pair (uniform deterministic sample above ``max_pairs``)."""
    pairs = np.asarray(_sample_pairs(len(series), max_pairs, seed), dtype=int)
    if not len(pairs):
        return pd.DataFrame(columns=["distance_km", "dcor"])
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    dists = haversine_km(lat[pairs[:, 0]], lon[pairs[:, 0]], lat[pairs[:, 1]], lon[pairs[:, 1]])
    centred = [_centered(row) for row in series.to_numpy(dtype=float)]
    dcors = [_dcor_centered(centred[i], centred[j]) for i, j in pairs]
    out = pd.DataFrame({"distance_km": dists, "dcor": np.asarray(dcors, dtype=float)})
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def correlogram(pairs: pd.DataFrame, bins=DIST_BINS_KM) -> pd.DataFrame:
    """Mean/std/count of dCor in fixed distance bins (default 50 km, 0-2000 km)."""
    if pairs.empty:
        return pd.DataFrame(columns=["bin", "mean", "std", "count", "radius_km"])
    work = pairs.copy()
    work["bin"] = pd.cut(work["distance_km"], bins=bins)
    agg = work.dropna(subset=["bin"]).groupby("bin", observed=True)["dcor"].agg(["mean", "std", "count"]).reset_index()
    agg["radius_km"] = agg["bin"].map(lambda iv: float(iv.mid)).astype(float)
    return agg


def critical_radius(curve: pd.DataFrame, threshold: float) -> float:
    """First bin midpoint where mean dCor falls below ``threshold`` (NaN if never)."""
    if curve.empty:
        return float("nan")
    below = curve.loc[pd.to_numeric(curve["mean"], errors="coerce") < threshold]
    return float(below["radius_km"].iloc[0]) if not below.empty else float("nan")
