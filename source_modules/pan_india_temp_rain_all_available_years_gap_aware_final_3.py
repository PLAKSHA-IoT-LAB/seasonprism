# -*- coding: utf-8 -*-
"""Pan-India annual temperature and rainfall trends.

CANONICAL MODULE 4 — SECTION 5 PAN-INDIA ANNUAL TEMPERATURE/RAINFALL TRENDS (legacy filename suffix _3.py)
Purpose: estimate 1981–2025 annual temperature and rainfall trends while retaining locations with incomplete annual records.
Inputs: per-location hourly ERA5 files and location metadata; source timestamps are already IST.
Outputs: location-level annual trend CSV, location-year coverage audit, cohort/test summary, error log, national trend maps and a run-specific methodology record.
Method: duplicate-hour averaging; complete-day temperature means and rainfall sums; accept each annual metric at >=90% valid complete-day coverage; do not impute missing days/years or scale rainfall. Estimate original-series Sen slopes using actual calendar years. Use AR(1)-GLS because gaps exist, with covariance rho raised to the actual year separation; use MMK and TFPW-MK only for complete regularly spaced 45-year records.
Execution/dependency: independent raw-data branch. Annual threshold is configurable, default 90%; changing it changes cohort membership and must be reflected in the audit and manuscript counts.

STUDY DESIGN
------------
Study period: 1981–2025 inclusive (45 calendar years); default 1,163 locations.
All locations in the supplied audit are retained when they have at least 43 accepted annual values under the adopted 90% rule.

HOURLY-TO-ANNUAL AGGREGATION
----------------------------
1. Source timestamps are already IST. They are used as supplied; no timezone
   conversion, offset, or midpoint adjustment is applied.
2. An hourly bin is the timestamp floored to its hour. Duplicate rows within an
   hourly bin are averaged, preventing duplicate records from inflating coverage.
3. A valid day requires 24 distinct hourly bins with finite values, evaluated
   separately for temperature and precipitation.
4. Daily temperature is the mean of the 24 valid hourly temperature values.
   Annual temperature is the mean of accepted complete-day means.
5. Daily precipitation is the sum of hourly precipitation values. Annual rainfall
   is the sum of accepted complete-day totals.
6. A year is retained when at least 90% of calendar days are complete
   (at least 329/365 non-leap days; 330/366 leap days). Failed years remain NaN.
7. Missing days are not imputed. Missing annual years are not interpolated,
   substituted, or backfilled. Annual rainfall is never scaled to compensate for
   missing days. The coverage audit records all numerators, denominators, and
   reasons for rejecting annual values.

OBSERVED COVERAGE AUDIT FOR THE CURRENT 1,163-LOCATION DATASET
--------------------------------------------------------------
The supplied 1981–2025 coverage audit establishes the following identical
coverage pattern for temperature and precipitation:
- 636 locations have all 45 accepted years.
- 527 locations are expected to have 43 accepted years each after reclassification to 90%.
- For those 527 locations, the years remaining below 90% are 2015 and 2025; 2004, 2014 and 2023 pass.
- No location has fewer than 43 accepted years in the supplied audit after reclassification.
These counts are recalculated from each execution's source files and printed;
they are not hard-coded into the analysis.

TREND ESTIMATION AND INFERENCE
------------------------------
A. Sen magnitude for EVERY eligible location:
   - Theil–Sen slope is calculated from the original annual series using the
     actual calendar-year coordinate (not the compressed observation index).
   - The reported rate is slope × 10, i.e. °C/decade or mm/decade.
   - No bootstrap confidence intervals and no ITA are calculated.

B. One common calendar-gap-aware parametric test for ALL locations:
   - AR(1)-GLS is used because some location series contain missing calendar
     years. It retains the actual year coordinates and models stationary AR(1)
     residual dependence across the observed calendar gaps.
   - The observed-year covariance is R[i,j] = rho ** abs(year[i] - year[j]);
     therefore a 2003-to-2005 observation pair is treated as a two-year gap,
     not as adjacent observations.
   - The slope is tested by a profile likelihood-ratio comparison of the full
     intercept-plus-linear-trend model against an intercept-only null model. The
     AR(1) parameter is re-estimated under each model; the likelihood-ratio
     statistic is assessed against chi-square(1). A gap of d years contributes
     rho**d to the covariance, rather than treating the next observed value as
     one year later. This is a parametric linear-trend test, not an MK test.
   - The AR(1)-GLS result is available for both the 45-year and 43-year cohorts,
     enabling one like-for-like inferential layer across all retained locations.

C. Conventional non-parametric autocorrelation-adjusted sensitivity tests:
   - Hamed–Rao Modified Mann–Kendall (MMK) and Yue–Wang TFPW-MK are run only
     for the 636 series with every annual value from 1981 through 2025.
   - These standard implementations require regular annual spacing. They are
     deliberately not run on the 43-observation cohort after compressing gaps.
   - Their p-values are evaluated independently at p < 0.05; a location need not
     pass both. The original-series Sen slope is reported for each test only
     when that test is individually significant.
   - For the 527 incomplete records, the two conventional p-values are NaN and
     the status explicitly states why. Their Sen estimates and AR(1)-GLS results
     still use every accepted observation and its actual year.

OUTPUTS
-------
- Main annual trends CSV: all locations, all accepted annual values, actual-year
  Sen estimates, common AR(1)-GLS inference, and the 45-year-cohort MMK/TFPW results.
- Annual daily-coverage audit CSV: one row per location-year.
- Separate test-summary CSV: cohort sizes and independent significance counts.
- Main two-panel India map: common AR(1)-GLS inference for all eligible locations.
- Secondary two-panel India map: independent MMK/TFPW results for complete
  45-year records only.
- Methodology TXT: a run-specific methods and cohort-count record.

Important interpretation: AR(1)-GLS assumes a linear mean trend and Gaussian,
stationary AR(1) residuals. It is provided as the common calendar-gap-aware test;
MMK and TFPW-MK remain separate non-parametric sensitivity tests on the regular
45-year cohort. These tests are not interchangeable and are labelled separately.
"""

from __future__ import annotations

import os
import math
import warnings
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, chi2
from scipy.optimize import minimize_scalar
from scipy.linalg import cho_factor, cho_solve

import matplotlib
matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
import geopandas as gpd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# CONFIGURATION
# =============================================================================
WORKSPACE = os.environ.get("CLIMATOLOGY_WORKSPACE", "/home/administrator/pg_era5_workspace")
DATA_DIR = Path(os.environ.get("CLIMATOLOGY_DAILY_INPUT_DIR", str(Path(WORKSPACE) / "extracted_csvs")))
LOCS_PATH = Path(os.environ.get("CLIMATOLOGY_LOCS_CSV", str(Path(WORKSPACE) / "sampled_1000_locations.csv")))
GEOJSON = Path(os.environ.get("CLIMATOLOGY_GEOJSON", str(Path(WORKSPACE) / "india-composite.geojson")))
OUT = Path(os.environ.get("CLIMATE_OUTPUT_DIR", str(Path(WORKSPACE) / "new_run" / "module_4_annual_trends")))
OUT.mkdir(parents=True, exist_ok=True)

START_YEAR = int(os.environ.get("SECTION5_START_YEAR", "1981"))
END_YEAR = int(os.environ.get("SECTION5_END_YEAR", "2025"))
YEARS = np.arange(START_YEAR, END_YEAR + 1, dtype=int)
if START_YEAR != 1981 or END_YEAR != 2025 or len(YEARS) != 45:
    raise ValueError("This Section 5 module is specified for exactly 1981-2025 (45 consecutive years).")
ALPHA = 0.05
EXPECTED_HOURLY_SLOTS_PER_DAY = 24
MIN_ANNUAL_VALID_DAY_COVERAGE_PCT = float(
    os.environ.get("SECTION5_MIN_ANNUAL_DAY_COVERAGE_PCT", "90.0")
)
if not (0.0 < MIN_ANNUAL_VALID_DAY_COVERAGE_PCT <= 100.0):
    raise ValueError("SECTION5_MIN_ANNUAL_DAY_COVERAGE_PCT must be in (0, 100].")

# A location is retained for trend analysis with at least 40 accepted years (configurable).
MIN_TREND_OBSERVATIONS = int(os.environ.get("SECTION5_MIN_TREND_OBSERVATIONS", "40"))
if MIN_TREND_OBSERVATIONS < 8:
    raise ValueError("SECTION5_MIN_TREND_OBSERVATIONS must be >= 8.")

# Keep execution bounded by default; override on the server when appropriate.
DEFAULT_WORKERS = min(8, max(1, (os.cpu_count() or 2) - 2))
N_JOBS = max(1, int(os.environ.get("CLIMATE_TREND_N_JOBS", os.environ.get("CLIMATE_N_JOBS", DEFAULT_WORKERS))))
SHOW_PLOTS = os.environ.get("CLIMATE_SHOW_PLOTS", "0").strip().lower() in {"1", "true", "yes"}

TREND_CSV = OUT / f"section5_annual_temperature_rainfall_trends_{START_YEAR}_{END_YEAR}.csv"
SUMMARY_CSV = OUT / f"section5_trend_test_cohort_summary_{START_YEAR}_{END_YEAR}.csv"
ERROR_CSV = OUT / "section5_location_input_errors.csv"
COVERAGE_AUDIT_CSV = OUT / f"section5_annual_daily_coverage_audit_{START_YEAR}_{END_YEAR}.csv"
MAP_PNG = OUT / f"section5_pan_india_temperature_rainfall_trends_{START_YEAR}_{END_YEAR}.png"
MMK_TFPW_MAP_PNG = OUT / f"section5_pan_india_temperature_rainfall_MMK_TFPW_complete45_{START_YEAR}_{END_YEAR}.png"
METHODOLOGY_TXT = OUT / f"section5_methodology_missing_years_{START_YEAR}_{END_YEAR}.txt"


# =============================================================================
# EMBEDDED SECTION 0 TREND FOUNDATIONS (required helpers only)
# =============================================================================
@dataclass
class TrendDiagnostics:
    estimates: pd.DataFrame
    tests: pd.DataFrame
    transformed_series: pd.DataFrame
    warnings: list[str]
    time_unit: str = "year"
    alpha: float = 0.05


def _sen_slope(x: np.ndarray, y: np.ndarray, max_pairs: int = 5_000_000) -> float:
    """Exact Theil-Sen slope: median of all pairwise slopes."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    pair_count = n * (n - 1) // 2
    if pair_count > max_pairs:
        raise ValueError(f"Exact Sen slope needs {pair_count:,} pairwise slopes; max_pairs={max_pairs:,}.")
    i, j = np.triu_indices(n, k=1)
    dx = x[j] - x[i]
    valid = np.isfinite(dx) & (dx != 0)
    if not valid.any():
        raise ValueError("No valid pairwise time differences for Sen slope.")
    return float(np.median((y[j[valid]] - y[i[valid]]) / dx[valid]))


def _sen_intercept(x: np.ndarray, y: np.ndarray, slope: float) -> float:
    return float(np.median(np.asarray(y, dtype=float) - slope * np.asarray(x, dtype=float)))


def _mk_s_and_var(y: np.ndarray) -> tuple[float, float, float]:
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


def _acf_biased(values: np.ndarray, nlags: int) -> np.ndarray:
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


def _mk_test(y: np.ndarray, alpha: float = 0.05, variance_factor: float = 1.0) -> dict:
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


def _hamed_rao_mmk(y: np.ndarray, slope_per_step: float, alpha: float = 0.05) -> dict:
    n = len(y)
    s, base_var, tau = _mk_s_and_var(y)
    if n < 3 or base_var <= 0:
        return _mk_test(y, alpha)
    detrended = np.asarray(y, dtype=float) - np.arange(1, n + 1, dtype=float) * slope_per_step
    ranks = rankdata(detrended, method="average")
    acf = _acf_biased(ranks, nlags=n - 1)
    bound = norm.ppf(1 - alpha / 2) / np.sqrt(n)
    terms = [(n-k) * (n-k-1) * (n-k-2) * acf[k]
             for k in range(1, n) if abs(acf[k]) > bound]
    sn = float(np.sum(terms)) if terms else 0.0
    correction = 1.0 + (2.0 / (n * (n-1) * (n-2))) * abs(sn)
    result = _mk_test(y, alpha, variance_factor=correction)
    result["kendall_tau"] = tau
    return result


def _tfpw_test(y: np.ndarray, slope_per_step: float, alpha: float = 0.05) -> dict:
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


def _ar1_gls_trend_test(y: np.ndarray, years: np.ndarray) -> dict:
    """Gaussian AR(1)-GLS linear-trend likelihood-ratio test with actual gaps.

    For observed times t_i, Cov(e_i, e_j) = sigma^2 * rho**abs(t_i-t_j).
    The slope is tested by comparing the full linear-mean model against an
    intercept-only null model, re-estimating rho under each model. The p-value
    is the asymptotic chi-square(1) likelihood-ratio p-value.
    """
    y = np.asarray(y, dtype=float)
    years = np.asarray(years, dtype=float)
    if y.ndim != 1 or years.ndim != 1 or y.size != years.size:
        raise ValueError("AR1-GLS requires one-dimensional y and years of equal length")
    if y.size < 8 or not np.isfinite(y).all() or not np.isfinite(years).all():
        raise ValueError("AR1-GLS requires at least 8 finite annual observations")
    if np.any(np.diff(years) <= 0):
        raise ValueError("AR1-GLS years must be strictly increasing")
    gaps = np.abs(years[:, None] - years[None, :])
    if not np.allclose(gaps, np.round(gaps), atol=1e-10):
        raise ValueError("AR1-GLS expects integer annual calendar-year gaps")

    n = y.size
    x = years - float(np.mean(years))
    X_full = np.column_stack((np.ones(n, dtype=float), x))
    X_null = np.ones((n, 1), dtype=float)

    def profile_at(rho: float, X: np.ndarray, return_fit: bool = False):
        # Evaluate rho^calendar_gap without fractional-power ambiguity for rho < 0.
        abs_r = abs(float(rho))
        R = np.power(abs_r, gaps)
        if rho < 0:
            odd = (np.mod(gaps, 2) == 1)
            R[odd] *= -1.0
        R = (R + R.T) * 0.5
        try:
            cf = cho_factor(R, lower=True, check_finite=False)
            Rinv_X = cho_solve(cf, X, check_finite=False)
            Rinv_y = cho_solve(cf, y, check_finite=False)
            Xt_Rinv_X = X.T @ Rinv_X
            beta_cov_unit = np.linalg.inv(Xt_Rinv_X)
            beta = beta_cov_unit @ (X.T @ Rinv_y)
            residual = y - X @ beta
            Rinv_resid = cho_solve(cf, residual, check_finite=False)
            q = float(residual @ Rinv_resid)
            q = max(q, 1e-14)
            logdet = 2.0 * float(np.log(np.diag(cf[0])).sum())
            sigma2_ml = q / n
            nll = 0.5 * (n * (math.log(2.0 * math.pi) + math.log(sigma2_ml) + 1.0) + logdet)
            if return_fit:
                sigma2_unbiased = q / max(n - X.shape[1], 1)
                cov_beta = beta_cov_unit * sigma2_unbiased
                se_slope = (float(np.sqrt(max(cov_beta[1, 1], 0.0))) if X.shape[1] > 1 else np.nan)
                return nll, beta, se_slope, sigma2_unbiased
            return nll
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return (np.inf, None, np.nan, np.nan) if return_fit else np.inf

    def fit_profile(X: np.ndarray):
        opt = minimize_scalar(
            lambda r: profile_at(float(r), X),
            bounds=(-0.98, 0.98), method="bounded",
            options={"xatol": 1e-4, "maxiter": 100},
        )
        if not opt.success or not np.isfinite(opt.fun):
            raise RuntimeError("AR1-GLS likelihood optimization failed")
        rho = float(opt.x)
        fitted = profile_at(rho, X, return_fit=True)
        if fitted[1] is None:
            raise RuntimeError("AR1-GLS could not recover fitted coefficients")
        return rho, fitted

    rho_full, full = fit_profile(X_full)
    rho_null, null = fit_profile(X_null)
    nll_full, beta, se_slope, sigma2 = full
    nll_null = null[0]
    lr_stat = max(0.0, float(2.0 * (nll_null - nll_full)))
    p_value = float(chi2.sf(lr_stat, df=1))
    return {
        "p_value": p_value,
        "likelihood_ratio": lr_stat,
        "gls_slope_per_year": float(beta[1]),
        "gls_intercept_at_mean_year": float(beta[0]),
        "gls_slope_standard_error": se_slope,
        "rho_annual": rho_full,
        "rho_null_annual": rho_null,
        "residual_sigma": float(np.sqrt(sigma2)),
        "n_observations": int(n),
        "degrees_freedom": 1,
        "rho_near_search_boundary": bool(abs(rho_full) >= 0.975 or abs(rho_null) >= 0.975),
        "converged": True,
    }


def analyze_trends(
    y,
    time=None,
    *,
    alpha: float = 0.05,
    max_pairs: int = 5_000_000,
    require_regular_spacing: bool = True,
    bootstrap_reps: int = 0,
    random_state: int = 42,
) -> TrendDiagnostics:
    """Section 0-compatible Sen + Hamed-Rao MMK + TFPW-MK analysis.

    Bootstrap arguments are accepted for compatibility but no confidence
    intervals are calculated. MMK/TFPW tests require a complete equally spaced
    annual series. Sen slope is always calculated from the available observations.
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
    estimates = pd.DataFrame({"estimate": [slope, intercept]},
                             index=["sen_slope_original", "sen_intercept_original"])

    equally_spaced = len(xx) >= 8 and np.allclose(np.diff(xx), np.diff(xx)[0], rtol=1e-8, atol=1e-10)
    if len(mask) != int(mask.sum()) or (n0 > 1 and not np.all(np.diff(np.flatnonzero(mask)) == 1)):
        equally_spaced = False
    warnings_out: list[str] = []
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
                "method": label,
                "p_value": p,
                "z": float(result["z"]),
                "kendall_tau": float(result["kendall_tau"]),
                "significant": bool(np.isfinite(p) and p < alpha),
                "trend": "increasing" if result["kendall_tau"] > 0 else
                         "decreasing" if result["kendall_tau"] < 0 else "no trend",
            })
    else:
        for label in ("Modified Mann-Kendall (Hamed-Rao)",
                      "Trend-free pre-whitening MK (TFPW-MK)"):
            rows.append({"method": label, "p_value": np.nan, "z": np.nan,
                         "kendall_tau": np.nan, "significant": False, "trend": "not_tested"})
    tests = pd.DataFrame(rows).set_index("method")
    transformed = pd.DataFrame({"time_numeric": xx, "observed": yy,
                                "sen_fitted_original": intercept + slope * xx})
    return TrendDiagnostics(estimates, tests, transformed, warnings_out)


# =============================================================================
# INPUT AND ANNUAL AGGREGATION
# =============================================================================
def _aggregate_hourly_to_annual(raw: pd.DataFrame, name: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate hourly inputs, accepting annual values only with complete daily coverage.

    A valid day has 24 distinct hourly bins with finite observations for the
    corresponding variable. An annual metric is accepted when the valid-day
    coverage is at least MIN_ANNUAL_VALID_DAY_COVERAGE_PCT. Temperature and
    rainfall are assessed independently. Missing days/hours are never imputed;
    annual rainfall is not rescaled for missing days.

    Returns
    -------
    annual : DataFrame indexed by all requested study years. The columns
        annual_mean_temperature_c and annual_rainfall_total_mm are NaN unless
        the corresponding variable meets the configured annual day-coverage threshold.
    coverage : one row per location-year with calendar-day and hourly coverage
        diagnostics plus explicit acceptance/rejection reasons.
    """
    required = ["time", "temperature_2m_celsius", "precipitation_mm"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise KeyError(f"{name}: hourly input missing required columns: {missing}")

    d = raw[required].copy()
    if pd.api.types.is_numeric_dtype(d["time"]):
        d["time"] = pd.to_datetime(d["time"], unit="s", errors="coerce")
    else:
        d["time"] = pd.to_datetime(d["time"], errors="coerce")
    # If an explicit timezone is present, remove only the timezone annotation;
    # preserve the supplied wall-clock timestamp as-is (no timezone conversion).
    if isinstance(d["time"].dtype, pd.DatetimeTZDtype):
        d["time"] = d["time"].dt.tz_localize(None)
    d = d.dropna(subset=["time"])
    d = d.loc[d["time"].dt.year.between(START_YEAR, END_YEAR)].copy()
    for col in ("temperature_2m_celsius", "precipitation_mm"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    if d.empty:
        raise ValueError(f"{name}: no timestamped hourly observations in {START_YEAR}-{END_YEAR}.")

    # The source is hourly. Collapse multiple records falling in the same hourly
    # bin to one value so duplicated/sub-hourly rows cannot inflate hourly coverage
    # or precipitation totals. The mean is used within a bin; daily precipitation
    # then sums the resulting hourly values.
    d["hour_bin"] = d["time"].dt.floor("h")
    hourly = d.groupby("hour_bin", sort=True).agg(
        temperature_2m_celsius=("temperature_2m_celsius", "mean"),
        precipitation_mm=("precipitation_mm", "mean"),
    )
    hourly["date"] = hourly.index.normalize()

    # Aggregate within each date, retaining counts of distinct valid hourly bins.
    grouped = hourly.groupby("date", sort=True)
    daily = pd.DataFrame(index=pd.date_range(
        f"{START_YEAR}-01-01", f"{END_YEAR}-12-31", freq="D", name="date"
    ))
    daily["temperature_candidate_daily_mean_c"] = grouped["temperature_2m_celsius"].mean().reindex(daily.index)
    daily["rainfall_candidate_daily_total_mm"] = grouped["precipitation_mm"].sum(min_count=1).reindex(daily.index)
    daily["temperature_valid_hour_slots"] = grouped["temperature_2m_celsius"].count().reindex(daily.index).fillna(0).astype(int)
    daily["rainfall_valid_hour_slots"] = grouped["precipitation_mm"].count().reindex(daily.index).fillna(0).astype(int)

    expected_slots = int(EXPECTED_HOURLY_SLOTS_PER_DAY)
    daily["temperature_valid_day"] = daily["temperature_valid_hour_slots"].eq(expected_slots)
    daily["rainfall_valid_day"] = daily["rainfall_valid_hour_slots"].eq(expected_slots)
    # Only a full 24-hour day contributes to accepted annual calculations.
    daily["temperature_daily_mean_c"] = daily["temperature_candidate_daily_mean_c"].where(daily["temperature_valid_day"])
    daily["rainfall_daily_total_mm"] = daily["rainfall_candidate_daily_total_mm"].where(daily["rainfall_valid_day"])
    daily["year"] = daily.index.year.astype(int)

    annual_rows = []
    coverage_rows = []
    for year in YEARS:
        year_days = daily.loc[daily["year"].eq(int(year))]
        expected_days = int(pd.Timestamp(int(year), 12, 31).dayofyear)
        expected_hour_count = expected_days * expected_slots

        t_slots = int(year_days["temperature_valid_hour_slots"].sum())
        r_slots = int(year_days["rainfall_valid_hour_slots"].sum())
        t_valid_days = int(year_days["temperature_valid_day"].sum())
        r_valid_days = int(year_days["rainfall_valid_day"].sum())
        t_any_days = int(year_days["temperature_valid_hour_slots"].gt(0).sum())
        r_any_days = int(year_days["rainfall_valid_hour_slots"].gt(0).sum())
        t_partial_days = int(((year_days["temperature_valid_hour_slots"] > 0) &
                              (year_days["temperature_valid_hour_slots"] < expected_slots)).sum())
        r_partial_days = int(((year_days["rainfall_valid_hour_slots"] > 0) &
                              (year_days["rainfall_valid_hour_slots"] < expected_slots)).sum())
        t_missing_days = expected_days - t_any_days
        r_missing_days = expected_days - r_any_days

        required_valid_days = int(math.ceil(
            (MIN_ANNUAL_VALID_DAY_COVERAGE_PCT / 100.0) * expected_days - 1e-12
        ))
        t_day_coverage_pct = 100.0 * t_valid_days / expected_days
        r_day_coverage_pct = 100.0 * r_valid_days / expected_days
        t_accepted = bool(t_valid_days >= required_valid_days)
        r_accepted = bool(r_valid_days >= required_valid_days)

        # Accepted annual values use only fully observed 24-hour days. Missing
        # days are excluded without temporal interpolation or rainfall rescaling.
        t_candidate = float(year_days["temperature_daily_mean_c"].mean()) if t_valid_days else np.nan
        r_candidate = float(year_days["rainfall_daily_total_mm"].sum(min_count=1)) if r_valid_days else np.nan
        annual_rows.append({
            "year": int(year),
            "annual_mean_temperature_c": t_candidate if t_accepted else np.nan,
            "annual_rainfall_total_mm": r_candidate if r_accepted else np.nan,
            "temperature_candidate_from_complete_days_c": t_candidate,
            "rainfall_candidate_from_complete_days_mm": r_candidate,
            "temperature_valid_days": t_valid_days,
            "rainfall_valid_days": r_valid_days,
            "temperature_days_with_any_data": t_any_days,
            "rainfall_days_with_any_data": r_any_days,
            "temperature_partial_days": t_partial_days,
            "rainfall_partial_days": r_partial_days,
            "temperature_missing_days": t_missing_days,
            "rainfall_missing_days": r_missing_days,
            "temperature_valid_hourly_slots": t_slots,
            "rainfall_valid_hourly_slots": r_slots,
            "temperature_hourly_coverage_pct": 100.0 * t_slots / expected_hour_count,
            "rainfall_hourly_coverage_pct": 100.0 * r_slots / expected_hour_count,
            "temperature_valid_day_coverage_pct": t_day_coverage_pct,
            "rainfall_valid_day_coverage_pct": r_day_coverage_pct,
            "minimum_valid_day_coverage_pct_required": MIN_ANNUAL_VALID_DAY_COVERAGE_PCT,
            "required_valid_days": required_valid_days,
            "expected_calendar_days": expected_days,
            "expected_hourly_slots": expected_hour_count,
            "temperature_annual_accepted": t_accepted,
            "rainfall_annual_accepted": r_accepted,
            "temperature_annual_rejection_reason": (
                "accepted_coverage_threshold_met" if t_accepted else
                f"valid_days_{t_valid_days}_below_required_{required_valid_days}_of_{expected_days}"
            ),
            "rainfall_annual_rejection_reason": (
                "accepted_coverage_threshold_met" if r_accepted else
                f"valid_days_{r_valid_days}_below_required_{required_valid_days}_of_{expected_days}"
            ),
        })
        coverage_rows.append({
            "name": str(name), "year": int(year),
            "expected_calendar_days": expected_days,
            "expected_hourly_slots": expected_hour_count,
            "minimum_valid_day_coverage_pct_required": MIN_ANNUAL_VALID_DAY_COVERAGE_PCT,
            "required_valid_days": required_valid_days,
            "temperature_valid_days": t_valid_days,
            "temperature_valid_day_coverage_pct": t_day_coverage_pct,
            "temperature_days_with_any_data": t_any_days,
            "temperature_partial_days": t_partial_days,
            "temperature_missing_days": t_missing_days,
            "temperature_valid_hourly_slots": t_slots,
            "temperature_hourly_coverage_pct": 100.0 * t_slots / expected_hour_count,
            "temperature_annual_accepted": t_accepted,
            "temperature_annual_rejection_reason": (
                "accepted_coverage_threshold_met" if t_accepted else
                f"valid_days_{t_valid_days}_below_required_{required_valid_days}_of_{expected_days}"
            ),
            "temperature_candidate_from_complete_days_c": t_candidate,
            "rainfall_valid_days": r_valid_days,
            "rainfall_valid_day_coverage_pct": r_day_coverage_pct,
            "rainfall_days_with_any_data": r_any_days,
            "rainfall_partial_days": r_partial_days,
            "rainfall_missing_days": r_missing_days,
            "rainfall_valid_hourly_slots": r_slots,
            "rainfall_hourly_coverage_pct": 100.0 * r_slots / expected_hour_count,
            "rainfall_annual_accepted": r_accepted,
            "rainfall_annual_rejection_reason": (
                "accepted_coverage_threshold_met" if r_accepted else
                f"valid_days_{r_valid_days}_below_required_{required_valid_days}_of_{expected_days}"
            ),
            "rainfall_candidate_from_complete_days_mm": r_candidate,
        })

    annual = pd.DataFrame(annual_rows).set_index("year").reindex(YEARS)
    annual.index.name = "year"
    coverage = pd.DataFrame(coverage_rows)
    return annual, coverage


def load_location_annual_series(name: str) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Read one location's hourly CSV and create strict annual metrics + coverage audit."""
    path = DATA_DIR / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Location source CSV not found: {path}")
    raw = pd.read_csv(path)
    if "timestamp_ist" in raw.columns and "time" not in raw.columns:
        raw = raw.rename(columns={"timestamp_ist": "time"})
    annual, coverage = _aggregate_hourly_to_annual(raw, name=name)
    return annual, coverage, int(len(raw))


# =============================================================================
# PER-LOCATION TREND DIAGNOSTICS — INDEPENDENT TEST GATES
# =============================================================================
def _pvalue_for_method(diag: TrendDiagnostics, method: str) -> float:
    if method not in diag.tests.index:
        return np.nan
    try:
        value = float(diag.tests.loc[method, "p_value"])
        return value if np.isfinite(value) else np.nan
    except (TypeError, ValueError, KeyError):
        return np.nan


def _analyse_one_metric(values: pd.Series, metric_label: str, unit: str, coverage: pd.DataFrame) -> dict:
    """Analyse all accepted annual observations without compressing calendar time."""
    values = pd.to_numeric(values, errors="coerce")
    years_all = values.index.to_numpy(dtype=float)
    y_all = values.to_numpy(dtype=float)
    valid = np.isfinite(y_all) & np.isfinite(years_all)
    y, years = y_all[valid], years_all[valid]
    n = int(y.size)

    cov_col = f"{metric_label}_annual_accepted"
    day_pct_col = f"{metric_label}_valid_day_coverage_pct"
    accepted = coverage[cov_col].fillna(False).astype(bool) if cov_col in coverage else pd.Series(False, index=coverage.index)
    n_cov = int(accepted.sum())
    day_pct = pd.to_numeric(coverage.get(day_pct_col, pd.Series(dtype=float)), errors="coerce")
    rejected_years = coverage.loc[~accepted, "year"].astype(int).tolist() if "year" in coverage else []
    is_full_45 = bool(
        n == len(YEARS) and n_cov == len(YEARS)
        and np.array_equal(years.astype(int), YEARS)
        and np.array_equal(values.index.to_numpy(dtype=int), YEARS)
    )

    out = {
        "n_valid_years": n,
        "n_coverage_qualified_years": n_cov,
        "valid_years": ";".join(map(str, years.astype(int).tolist())),
        "first_valid_year": int(years[0]) if n else np.nan,
        "last_valid_year": int(years[-1]) if n else np.nan,
        "minimum_annual_valid_day_coverage_pct": float(day_pct.min()) if day_pct.notna().any() else np.nan,
        "mean_annual_valid_day_coverage_pct": float(day_pct.mean()) if day_pct.notna().any() else np.nan,
        "rejected_coverage_years": ";".join(map(str, rejected_years)),
        "complete_45_year_series": is_full_45,
        "sen_slope_candidate_per_decade": np.nan,
        "gls_ar1_p_value": np.nan,
        "gls_ar1_significant": False,
        "gls_ar1_likelihood_ratio": np.nan,
        "gls_ar1_t_statistic": np.nan,
        "gls_ar1_slope_per_decade": np.nan,
        "gls_ar1_slope_se_per_year": np.nan,
        "gls_ar1_rho_annual": np.nan,
        "gls_ar1_rho_null_annual": np.nan,
        "gls_ar1_residual_sigma": np.nan,
        "gls_ar1_df": np.nan,
        "gls_ar1_near_boundary": False,
        "gls_ar1_reported_sen_slope_per_decade": np.nan,
        "mmk_p_value": np.nan,
        "mmk_significant": False,
        "tfpw_mk_p_value": np.nan,
        "tfpw_mk_significant": False,
        "mmk_reported_sen_slope_per_decade": np.nan,
        "tfpw_mk_reported_sen_slope_per_decade": np.nan,
        "mmk_reported_direction": "not_reported",
        "tfpw_mk_reported_direction": "not_reported",
        "trend_test_status": "insufficient_valid_years",
        "mmk_tfpw_status": "not_tested",
        "trend_test_warning": "",
    }

    if n < MIN_TREND_OBSERVATIONS:
        return out

    # Sen slope always uses the original calendar-year coordinates.
    try:
        sen_per_year = _sen_slope(years, y)
        sen_per_decade = float(sen_per_year * 10.0)
        out["sen_slope_candidate_per_decade"] = sen_per_decade
    except Exception as exc:
        out["trend_test_status"] = f"sen_error:{type(exc).__name__}:{exc}"
        return out

    # Common gap-aware test for every retained series, including incomplete-year records.
    try:
        gls = _ar1_gls_trend_test(y, years)
        gls_p = float(gls["p_value"])
        gls_sig = bool(np.isfinite(gls_p) and gls_p < ALPHA)
        out.update({
            "gls_ar1_p_value": gls_p,
            "gls_ar1_significant": gls_sig,
            "gls_ar1_likelihood_ratio": gls["likelihood_ratio"],
            "gls_ar1_t_statistic": np.nan,
            "gls_ar1_slope_per_decade": gls["gls_slope_per_year"] * 10.0,
            "gls_ar1_slope_se_per_year": gls["gls_slope_standard_error"],
            "gls_ar1_rho_annual": gls["rho_annual"],
            "gls_ar1_rho_null_annual": gls["rho_null_annual"],
            "gls_ar1_residual_sigma": gls["residual_sigma"],
            "gls_ar1_df": gls["degrees_freedom"],
            "gls_ar1_near_boundary": gls["rho_near_search_boundary"],
            "gls_ar1_reported_sen_slope_per_decade": sen_per_decade if gls_sig else np.nan,
        })
    except Exception as exc:
        out["trend_test_warning"] = f"AR1_GLS_error:{type(exc).__name__}:{exc}"
        gls_sig = False

    # Canonical Hamed–Rao and Yue–Wang implementations are used only when every
    # calendar year is present. Never compress 2003 and 2005 into adjacent lags.
    if is_full_45:
        try:
            diag = analyze_trends(
                y, time=years, alpha=ALPHA, bootstrap_reps=0,
                random_state=42, require_regular_spacing=True,
            )
            mmk = diag.tests.loc["Modified Mann-Kendall (Hamed-Rao)"]
            tfpw = diag.tests.loc["Trend-free pre-whitening MK (TFPW-MK)"]
            mmk_p = float(mmk["p_value"])
            tfpw_p = float(tfpw["p_value"])
            mmk_sig = bool(np.isfinite(mmk_p) and mmk_p < ALPHA)
            tfpw_sig = bool(np.isfinite(tfpw_p) and tfpw_p < ALPHA)
            direction = "increasing" if sen_per_decade > 0 else "decreasing" if sen_per_decade < 0 else "no net change"
            out.update({
                "mmk_p_value": mmk_p,
                "mmk_significant": mmk_sig,
                "tfpw_mk_p_value": tfpw_p,
                "tfpw_mk_significant": tfpw_sig,
                "mmk_reported_sen_slope_per_decade": sen_per_decade if mmk_sig else np.nan,
                "tfpw_mk_reported_sen_slope_per_decade": sen_per_decade if tfpw_sig else np.nan,
                "mmk_reported_direction": direction if mmk_sig else "not_reported",
                "tfpw_mk_reported_direction": direction if tfpw_sig else "not_reported",
                "mmk_tfpw_status": (
                    "both_tests_significant" if mmk_sig and tfpw_sig else
                    "MMK_only_significant" if mmk_sig else
                    "TFPW_MK_only_significant" if tfpw_sig else
                    "neither_test_significant"
                ),
            })
        except Exception as exc:
            out["mmk_tfpw_status"] = f"complete_series_test_error:{type(exc).__name__}:{exc}"
    else:
        out["mmk_tfpw_status"] = "not_run_irregular_annual_sampling_use_actual_year_AR1_GLS"

    if np.isfinite(out["gls_ar1_p_value"]):
        out["trend_test_status"] = (
            "AR1_GLS_significant" if gls_sig else "AR1_GLS_not_significant"
        )
        if is_full_45:
            out["trend_test_status"] += ";_45y_MMK_TFPW_sensitivity_available"
    else:
        out["trend_test_status"] = "Sen_estimated_but_AR1_GLS_failed"
    if out["gls_ar1_near_boundary"]:
        extra = "AR1 rho estimate near optimization bound; inspect diagnostics"
        out["trend_test_warning"] = (out["trend_test_warning"] + " | " + extra).strip(" | ")
    return out


def process_location(rec: dict) -> dict:
    name = str(rec["name"]).strip()
    out = {"name": name, "input_status": "ok", "_coverage_rows": []}
    try:
        annual, coverage, raw_rows = load_location_annual_series(name)
        out["raw_hourly_rows_study_period"] = raw_rows
        out["_coverage_rows"] = coverage.to_dict("records")
        for metric, col, unit in (
            ("temperature", "annual_mean_temperature_c", "C/decade"),
            ("rainfall", "annual_rainfall_total_mm", "mm/decade"),
        ):
            result = _analyse_one_metric(annual[col], metric, unit, coverage)
            for key, value in result.items():
                out[f"{metric}_{key}"] = value
            # The main trend CSV also retains all yearly accepted values and
            # coverage counts; the separate coverage audit is easier to inspect.
            for year in YEARS:
                out[f"{metric}_{int(year)}"] = (
                    float(annual.loc[year, col]) if pd.notna(annual.loc[year, col]) else np.nan
                )
                for suffix in (
                    "valid_days", "days_with_any_data", "partial_days", "missing_days",
                    "valid_hourly_slots", "hourly_coverage_pct",
                    "annual_accepted", "annual_rejection_reason",
                ):
                    coverage_col = f"{metric}_{suffix}"
                    out[f"{metric}_{suffix}_{int(year)}"] = coverage.loc[
                        coverage["year"].eq(int(year)), coverage_col
                    ].iloc[0]
    except Exception as exc:
        out["input_status"] = f"input_error:{type(exc).__name__}:{exc}"
        out["error_traceback"] = traceback.format_exc(limit=8)
        out["_coverage_rows"] = []
        for metric in ("temperature", "rainfall"):
            for key, value in {
                "n_valid_years": 0,
                "n_coverage_qualified_years": 0,
                "complete_45_year_series": False,
                "valid_years": "",
                "minimum_annual_valid_day_coverage_pct": np.nan,
                "mean_annual_valid_day_coverage_pct": np.nan,
                "rejected_coverage_years": ";".join(map(str, YEARS)),
                "sen_slope_candidate_per_decade": np.nan,
                "gls_ar1_p_value": np.nan, "gls_ar1_significant": False,
                "gls_ar1_likelihood_ratio": np.nan, "gls_ar1_slope_per_decade": np.nan,
                "gls_ar1_slope_se_per_year": np.nan, "gls_ar1_rho_annual": np.nan,
                "gls_ar1_rho_null_annual": np.nan, "gls_ar1_residual_sigma": np.nan,
                "gls_ar1_df": np.nan, "gls_ar1_near_boundary": False,
                "gls_ar1_reported_sen_slope_per_decade": np.nan,
                "mmk_p_value": np.nan, "mmk_significant": False,
                "tfpw_mk_p_value": np.nan, "tfpw_mk_significant": False,
                "mmk_reported_sen_slope_per_decade": np.nan,
                "tfpw_mk_reported_sen_slope_per_decade": np.nan,
                "mmk_reported_direction": "not_reported",
                "tfpw_mk_reported_direction": "not_reported",
                "mmk_tfpw_status": out["input_status"],
                "trend_test_warning": out["input_status"],
                "trend_test_status": out["input_status"],
            }.items():
                out[f"{metric}_{key}"] = value
    return out


# =============================================================================
# MAP: ONE FIGURE, TWO PANELS (TEMP LEFT, RAIN RIGHT)
# =============================================================================
def _slope_norm(values: np.ndarray) -> tuple[TwoSlopeNorm, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    vmax = float(np.nanpercentile(np.abs(v), 98)) if v.size else 1.0
    vmax = max(vmax, 1e-9)
    return TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax), vmax


def _plot_gls_panel(ax, gdf: gpd.GeoDataFrame, metric: str, title: str, unit: str) -> None:
    india_map.plot(ax=ax, color="#f0f0f0", edgecolor="black", linewidth=0.45, zorder=1)
    p = pd.to_numeric(gdf[f"{metric}_gls_ar1_p_value"], errors="coerce")
    slope = pd.to_numeric(gdf[f"{metric}_sen_slope_candidate_per_decade"], errors="coerce")
    tested = p.notna() & slope.notna()
    sig = tested & p.lt(ALPHA)
    nonsig = tested & ~sig
    unavailable = ~tested
    norm, _ = _slope_norm(slope.loc[sig].to_numpy(dtype=float))
    cmap = plt.get_cmap("RdBu_r")

    if nonsig.any():
        ax.scatter(gdf.loc[nonsig, "long"], gdf.loc[nonsig, "lat"],
                   marker="o", s=19, facecolors="none", edgecolors="grey",
                   linewidths=0.45, alpha=0.75, zorder=2)
    if unavailable.any():
        ax.scatter(gdf.loc[unavailable, "long"], gdf.loc[unavailable, "lat"],
                   marker="x", s=16, c="lightgrey", linewidths=0.55,
                   alpha=0.85, zorder=2)
    if sig.any():
        ax.scatter(gdf.loc[sig, "long"], gdf.loc[sig, "lat"],
                   c=slope.loc[sig], cmap=cmap, norm=norm,
                   marker="o", s=48, edgecolors="black", linewidths=0.35, zorder=3)

    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=7,
               markerfacecolor="#777777", markeredgecolor="black",
               label="AR(1)-GLS significant (p<0.05)"),
        Line2D([], [], marker="o", linestyle="", markersize=6,
               markerfacecolor="none", markeredgecolor="grey",
               label="Tested; not significant"),
        Line2D([], [], marker="x", linestyle="", markersize=6,
               color="lightgrey", label="Not tested / model failure"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=8.2,
              frameon=True, framealpha=0.95, borderpad=0.65, labelspacing=0.45)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = plt.colorbar(sm, ax=ax, shrink=0.64, pad=0.02)
    cb.set_label(f"Original-series Sen slope ({unit})\nblue = decreasing; red = increasing", fontsize=9.5)

    n_tested, n_sig = int(tested.sum()), int(sig.sum())
    n_up = int((sig & slope.gt(0)).sum())
    n_down = int((sig & slope.lt(0)).sum())
    ax.set_title(
        f"{title}\nAR(1)-GLS tested: {n_tested} | p<0.05: {n_sig}\n"
        f"Increasing Sen slope: {n_up} | Decreasing Sen slope: {n_down}",
        fontsize=12.2, fontweight="bold", pad=10,
    )
    ax.set_xlim(66, 99)
    ax.set_ylim(5, 38)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def create_two_panel_map(trends: pd.DataFrame) -> None:
    points = trends.copy()
    points["lat"] = pd.to_numeric(points["lat"], errors="coerce")
    points["long"] = pd.to_numeric(points["long"], errors="coerce")
    points = points.dropna(subset=["lat", "long"]).copy()
    gdf = gpd.GeoDataFrame(points, geometry=gpd.points_from_xy(points["long"], points["lat"]), crs="EPSG:4326")
    fig, axes = plt.subplots(1, 2, figsize=(20, 12), constrained_layout=True)
    _plot_gls_panel(axes[0], gdf, "temperature", "Annual mean temperature trend", "°C/decade")
    _plot_gls_panel(axes[1], gdf, "rainfall", "Annual rainfall-total trend", "mm/decade")
    fig.suptitle(
        f"Pan-India annual temperature and rainfall trends, {START_YEAR}–{END_YEAR}\n"
        "Common calendar-gap-aware AR(1)-GLS test; Sen magnitude from original annual values\n"
        f"Annual values require >= {MIN_ANNUAL_VALID_DAY_COVERAGE_PCT:.1f}% valid complete-day coverage; "
        "missing years are retained as gaps; rainfall is not rescaled",
        fontsize=14.5, fontweight="bold",
    )
    fig.savefig(MAP_PNG, dpi=240, bbox_inches="tight", facecolor="white")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)
    print(f"[Section 5] Saved all-location AR(1)-GLS map: {MAP_PNG}")


def create_mmk_tfpw_two_panel_map(trends: pd.DataFrame) -> None:
    """Secondary map; conventional MMK/TFPW is only defined for full 45-year records."""
    points = trends.copy()
    points["lat"] = pd.to_numeric(points["lat"], errors="coerce")
    points["long"] = pd.to_numeric(points["long"], errors="coerce")
    points = points.dropna(subset=["lat", "long"]).copy()
    gdf = gpd.GeoDataFrame(points, geometry=gpd.points_from_xy(points["long"], points["lat"]), crs="EPSG:4326")
    fig, axes = plt.subplots(1, 2, figsize=(20, 12), constrained_layout=True)
    for ax, metric, title, unit in (
        (axes[0], "temperature", "Annual mean temperature", "°C/decade"),
        (axes[1], "rainfall", "Annual rainfall total", "mm/decade"),
    ):
        india_map.plot(ax=ax, color="#f0f0f0", edgecolor="black", linewidth=0.45, zorder=1)
        p1 = pd.to_numeric(gdf[f"{metric}_mmk_p_value"], errors="coerce")
        p2 = pd.to_numeric(gdf[f"{metric}_tfpw_mk_p_value"], errors="coerce")
        slope = pd.to_numeric(gdf[f"{metric}_sen_slope_candidate_per_decade"], errors="coerce")
        tested = p1.notna() & p2.notna() & slope.notna()
        s1, s2 = tested & p1.lt(ALPHA), tested & p2.lt(ALPHA)
        both, only1, only2 = s1 & s2, s1 & ~s2, s2 & ~s1
        neither = tested & ~(s1 | s2)
        norm, _ = _slope_norm(slope.loc[s1 | s2].to_numpy(dtype=float))
        cmap = plt.get_cmap("RdBu_r")
        if neither.any():
            ax.scatter(gdf.loc[neither, "long"], gdf.loc[neither, "lat"], marker="o", s=20,
                       facecolors="none", edgecolors="grey", linewidths=0.45, zorder=2)
        marker_specs = [(only1, "o", "MMK only"), (only2, "s", "TFPW-MK only"), (both, "D", "Both tests")]
        for mask, marker, _label in marker_specs:
            if mask.any():
                ax.scatter(gdf.loc[mask, "long"], gdf.loc[mask, "lat"], c=slope.loc[mask],
                           cmap=cmap, norm=norm, marker=marker, s=49,
                           edgecolors="black", linewidths=0.35, zorder=3)
        handles = [
            Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor="#777777",
                   markeredgecolor="black", label="MMK only (p<0.05)"),
            Line2D([], [], marker="s", linestyle="", markersize=7, markerfacecolor="#777777",
                   markeredgecolor="black", label="TFPW-MK only (p<0.05)"),
            Line2D([], [], marker="D", linestyle="", markersize=7, markerfacecolor="#777777",
                   markeredgecolor="black", label="Both (p<0.05)"),
            Line2D([], [], marker="o", linestyle="", markersize=6, markerfacecolor="none",
                   markeredgecolor="grey", label="Neither significant"),
        ]
        ax.legend(handles=handles, loc="lower left", fontsize=8.0, frameon=True, framealpha=0.95)
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
        cb = plt.colorbar(sm, ax=ax, shrink=0.64, pad=0.02)
        cb.set_label(f"Original-series Sen slope ({unit})", fontsize=9.5)
        ax.set_title(f"{title}\nComplete annual records: {int(tested.sum())} | MMK: {int(s1.sum())} | TFPW-MK: {int(s2.sum())}",
                     fontsize=12.2, fontweight="bold", pad=10)
        ax.set_xlim(66, 99); ax.set_ylim(5, 38); ax.set_aspect("equal", adjustable="box"); ax.axis("off")
    fig.suptitle(
        f"Independent Hamed–Rao MMK and Yue–Wang TFPW-MK results, {START_YEAR}–{END_YEAR}\n"
        "Restricted to 45/45 consecutive accepted annual values; p<0.05 applied independently",
        fontsize=14.5, fontweight="bold",
    )
    fig.savefig(MMK_TFPW_MAP_PNG, dpi=240, bbox_inches="tight", facecolor="white")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)
    print(f"[Section 5] Saved complete-45-year MMK/TFPW map: {MMK_TFPW_MAP_PNG}")
def build_separate_test_summary(trends: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total = int(len(trends))

    def append_row(metric, statistic, test_name, p_col, slope_col,
                   cohort_45, cohort_incomplete, cohort_other, population_n, note):
        if p_col not in trends.columns or slope_col not in trends.columns:
            p = pd.Series(np.nan, index=trends.index)
            slope = pd.Series(np.nan, index=trends.index)
        else:
            p = pd.to_numeric(trends[p_col], errors="coerce")
            slope = pd.to_numeric(trends[slope_col], errors="coerce")
        tested = p.notna()
        sig = tested & p.lt(ALPHA) & slope.notna()
        rows.append({
            "Statistic": statistic,
            "Test": test_name,
            "Significance_rule": "two-sided p < 0.05",
            "Total_locations_in_dataset": total,
            "45_year_complete_locations": cohort_45,
            "incomplete_year_locations": cohort_incomplete,
            "other_year_count_locations": cohort_other,
            "Applicable_population": population_n,
            "Tested_locations": int(tested.sum()),
            "Significant_locations_with_reported_Sen_slope": int(sig.sum()),
            "Increasing": int((sig & slope.gt(0)).sum()),
            "Decreasing": int((sig & slope.lt(0)).sum()),
            "Median_original_series_Sen_slope_per_decade": float(slope.loc[sig].median()) if sig.any() else np.nan,
            "Unit": "°C/decade" if metric == "temperature" else "mm/decade",
            "Method_note": note,
        })

    for metric, statistic in (("temperature", "Annual mean temperature"), ("rainfall", "Annual rainfall total")):
        n_years = pd.to_numeric(trends.get(f"{metric}_n_valid_years", pd.Series(np.nan, index=trends.index)), errors="coerce")
        is_45 = trends.get(f"{metric}_complete_45_year_series", pd.Series(False, index=trends.index)).fillna(False).astype(bool)
        cohort_45 = int(is_45.sum())
        cohort_incomplete = int(n_years.between(MIN_TREND_OBSERVATIONS, 44).sum())
        cohort_other = int(total - cohort_45 - cohort_incomplete)
        append_row(
            metric, statistic, "AR(1)-GLS, actual calendar-year gaps",
            f"{metric}_gls_ar1_p_value", f"{metric}_gls_ar1_reported_sen_slope_per_decade",
            cohort_45, cohort_incomplete, cohort_other, total,
            "Common inferential test for all retained locations; AR(1) covariance uses actual year differences.",
        )
        append_row(
            metric, statistic, "Hamed–Rao MMK",
            f"{metric}_mmk_p_value", f"{metric}_mmk_reported_sen_slope_per_decade",
            cohort_45, cohort_incomplete, cohort_other, cohort_45,
            "Conventional MMK only on 45 consecutive accepted annual observations.",
        )
        append_row(
            metric, statistic, "Yue–Wang TFPW-MK",
            f"{metric}_tfpw_mk_p_value", f"{metric}_tfpw_mk_reported_sen_slope_per_decade",
            cohort_45, cohort_incomplete, cohort_other, cohort_45,
            "Conventional TFPW-MK only on 45 consecutive accepted annual observations.",
        )
    return pd.DataFrame(rows)


def write_methodology_record(trends: pd.DataFrame, errors: pd.DataFrame, coverage_audit: pd.DataFrame) -> None:
    total = int(len(trends))
    n45_t = int(trends.get("temperature_complete_45_year_series", pd.Series(False, index=trends.index)).fillna(False).sum())
    n45_r = int(trends.get("rainfall_complete_45_year_series", pd.Series(False, index=trends.index)).fillna(False).sum())
    n_incomplete_t = int(pd.to_numeric(trends.get("temperature_n_valid_years", pd.Series(dtype=float)), errors="coerce").between(1, 44).sum())
    n_incomplete_r = int(pd.to_numeric(trends.get("rainfall_n_valid_years", pd.Series(dtype=float)), errors="coerce").between(1, 44).sum())
    fail_years_t = sorted({int(y) for item in trends.get("temperature_rejected_coverage_years", pd.Series(dtype=str)).dropna()
                           for y in str(item).split(";") if y.strip().isdigit()})
    fail_years_r = sorted({int(y) for item in trends.get("rainfall_rejected_coverage_years", pd.Series(dtype=str)).dropna()
                           for y in str(item).split(";") if y.strip().isdigit()})
    failed_year_details = []
    if not coverage_audit.empty:
        for metric, prefix in (("temperature", "temperature"), ("rainfall", "rainfall")):
            accepted_col = f"{prefix}_annual_accepted"
            for year, group in coverage_audit.groupby("year", sort=True):
                failed = group.loc[~group[accepted_col].fillna(False).astype(bool)]
                if failed.empty:
                    continue
                valid_col = f"{prefix}_valid_days"
                missing_col = f"{prefix}_missing_days"
                partial_col = f"{prefix}_partial_days"
                cov_col = f"{prefix}_valid_day_coverage_pct"
                failed_year_details.append(
                    f"  {metric} {int(year)}: affected_locations={len(failed)}; "
                    f"valid_days_median={pd.to_numeric(failed[valid_col], errors='coerce').median():.0f}; "
                    f"wholly_missing_days_median={pd.to_numeric(failed[missing_col], errors='coerce').median():.0f}; "
                    f"partial_days_median={pd.to_numeric(failed[partial_col], errors='coerce').median():.0f}; "
                    f"day_coverage_median_pct={pd.to_numeric(failed[cov_col], errors='coerce').median():.2f}"
                )
    lines = [
        f"SECTION 5 — RUN METHODOLOGY RECORD ({START_YEAR}–{END_YEAR})",
        "=" * 72,
        f"Unique locations processed: {total}",
        f"Input errors: {len(errors)}",
        f"Temperature cohort: {n45_t} with 45/45 years; {n_incomplete_t} with fewer than 45 accepted years.",
        f"Rainfall cohort: {n45_r} with 45/45 years; {n_incomplete_r} with fewer than 45 accepted years.",
        f"Temperature rejected-year set observed: {fail_years_t}",
        f"Rainfall rejected-year set observed: {fail_years_r}",
        "Rejected-year coverage details (median across affected locations):",
        *(failed_year_details if failed_year_details else ["  None."]),
        "",
        f"Annual coverage threshold: >= {MIN_ANNUAL_VALID_DAY_COVERAGE_PCT:.3f}% complete calendar days.",
        "A valid day requires 24 distinct hourly bins with finite values, tested separately by variable.",
        "Temperature annual mean = mean of complete-day means.",
        "Rainfall annual total = sum of complete-day totals; no gap-based scaling.",
        "No day/year interpolation, replacement, or backfilling was performed.",
        "Source timestamps were interpreted as already IST and were not shifted.",
        "Sen slopes use actual calendar years and are multiplied by 10 for per-decade rates.",
        "AR(1)-GLS is the common all-location test; covariance uses rho^abs(actual year gap).",
        "Its slope p-value is a 1-df likelihood-ratio test; rho is re-estimated under the full and intercept-only models.",
        "Conventional Hamed–Rao MMK and Yue–Wang TFPW-MK were run only on regular 45-year series.",
        "For incomplete-year series, conventional MMK/TFPW p-values are intentionally left NaN; calendar gaps are not compressed.",
        "AR(1)-GLS assumes a linear trend and Gaussian stationary AR(1) errors; interpret it as a parametric test.",
        "MMK and TFPW-MK p-values are evaluated independently at two-sided p < 0.05.",
        "Original-series Sen slopes are reported for an individual test only when its own p-value < 0.05.",
        "No ITA and no bootstrap confidence intervals were computed.",
        "",
        "Interpretation of incomplete-year cohort: each accepted annual observation is used in both Sen and AR(1)-GLS inference at its true year; rejected years are absent/NaN, never compressed to adjacent lags.",
        "Output map 1 uses AR(1)-GLS across all locations. Output map 2 shows conventional MMK/TFPW-MK only for the full 45-year cohort.",
    ]
    METHODOLOGY_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("\n[Section 5 standalone] Pan-India annual temperature and rainfall trends")
    print(f"[Section 5] Workspace: {WORKSPACE}")
    print(f"[Section 5] Hourly source CSVs: {DATA_DIR}")
    print(f"[Section 5] Locations: {LOCS_PATH}")
    print(f"[Section 5] Output directory: {OUT}")
    print(f"[Section 5] Years: {START_YEAR}-{END_YEAR}; workers: {N_JOBS}")
    print(f"[Section 5] Annual acceptance: >= {MIN_ANNUAL_VALID_DAY_COVERAGE_PCT:.1f}% complete calendar days; "
          "each valid day requires 24 distinct finite hourly bins.")
    print("[Section 5] No missing-day/year interpolation, annual rainfall rescaling, or year substitution.")
    print("[Section 5] All retained observations keep their actual calendar-year coordinates.")
    print("[Section 5] Common test: calendar-gap-aware AR(1)-GLS; conventional MMK/TFPW only for complete 45-year series.")

    for path, label in ((LOCS_PATH, "Location table"), (GEOJSON, "India boundary GeoJSON")):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Hourly input directory not found: {DATA_DIR}")

    locations = pd.read_csv(LOCS_PATH)
    required_location_cols = {"name", "lat", "long"}
    missing = sorted(required_location_cols.difference(locations.columns))
    if missing:
        raise KeyError(f"Location table missing required columns: {missing}")
    locations = locations.copy()
    locations["name"] = locations["name"].astype(str).str.strip()
    locations = locations.drop_duplicates(subset=["name"], keep="first").reset_index(drop=True)
    if locations.empty:
        raise ValueError("Location table contains no locations.")

    global india_map
    india_map = gpd.read_file(GEOJSON)
    if india_map.empty:
        raise ValueError(f"India boundary file contains no features: {GEOJSON}")
    if india_map.crs is not None and str(india_map.crs).upper() != "EPSG:4326":
        india_map = india_map.to_crs("EPSG:4326")

    records = locations.to_dict("records")
    print(f"[Section 5] Processing {len(records)} unique locations.")
    results = Parallel(n_jobs=N_JOBS, verbose=5, batch_size=1)(
        delayed(process_location)(rec) for rec in records
    )
    coverage_rows, trend_records = [], []
    for result in results:
        row = dict(result)
        coverage_rows.extend(row.pop("_coverage_rows", []))
        trend_records.append(row)
    trends = pd.DataFrame(trend_records).merge(
        locations, on="name", how="left", validate="one_to_one", suffixes=("", "_metadata")
    )
    coverage_audit = pd.DataFrame(coverage_rows)
    coverage_audit.to_csv(COVERAGE_AUDIT_CSV, index=False, float_format="%.6g")
    trends.to_csv(TREND_CSV, index=False, float_format="%.8g")

    error_cols = [c for c in ("name", "input_status", "error_traceback") if c in trends.columns]
    errors = trends.loc[trends["input_status"].ne("ok"), error_cols].copy()
    if errors.empty:
        pd.DataFrame(columns=["name", "input_status", "error_traceback"]).to_csv(ERROR_CSV, index=False)
    else:
        for col in ("name", "input_status", "error_traceback"):
            if col not in errors.columns:
                errors[col] = np.nan
        errors.to_csv(ERROR_CSV, index=False)

    summary = build_separate_test_summary(trends)
    summary.to_csv(SUMMARY_CSV, index=False, float_format="%.6g")
    write_methodology_record(trends, errors, coverage_audit)

    # Cohort counts are computed from the newly generated source-based audit.
    t_n = pd.to_numeric(trends.get("temperature_n_valid_years", pd.Series(dtype=float)), errors="coerce")
    r_n = pd.to_numeric(trends.get("rainfall_n_valid_years", pd.Series(dtype=float)), errors="coerce")
    t45, t_incomplete = int(t_n.eq(45).sum()), int(t_n.between(MIN_TREND_OBSERVATIONS, 44).sum())
    r45, r_incomplete = int(r_n.eq(45).sum()), int(r_n.between(MIN_TREND_OBSERVATIONS, 44).sum())
    print("\n[Section 5] Location cohorts derived from this execution:")
    print(f"  Unique locations: {len(trends)}")
    print(f"  Temperature: 45 accepted years={t45}; incomplete-year records={t_incomplete}; other={len(trends)-t45-t_incomplete}")
    print(f"  Rainfall:    45 accepted years={r45}; incomplete-year records={r_incomplete}; other={len(trends)-r45-r_incomplete}")
    print(f"  Input failures: {len(errors)}/{len(trends)}")
    print("\n[Section 5] Test summary (independent p<0.05 gates):")
    print(summary.to_string(index=False))
    print(f"\n[Section 5] Methodology record: {METHODOLOGY_TXT}")
    print(f"[Section 5] Coverage audit: {COVERAGE_AUDIT_CSV}")

    create_two_panel_map(trends)
    create_mmk_tfpw_two_panel_map(trends)
    print("\n[Section 5] Outputs written:")
    for path in (TREND_CSV, SUMMARY_CSV, COVERAGE_AUDIT_CSV, ERROR_CSV,
                 MAP_PNG, MMK_TFPW_MAP_PNG, METHODOLOGY_TXT):
        print(f"  {path}")


if __name__ == "__main__":
    main()
