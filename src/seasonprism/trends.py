"""Trend tests for short annual series (ported verbatim from manuscript Module 4).

Sen slope (exact pairwise), Mann-Kendall, Hamed-Rao modified MK, TFPW-MK and a
gap-aware AR(1)-GLS likelihood-ratio test. ``analyze_trends`` runs Sen + MMK + TFPW.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, norm, rankdata

__all__ = ["TrendDiagnostics", "analyze_trends", "ar1_gls_trend_test", "sen_slope", "sen_intercept",
           "mk_test", "hamed_rao_mmk", "tfpw_test"]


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


# Public names (the underscored originals are kept so ported code reads 1:1 with the manuscript).
sen_slope = _sen_slope
sen_intercept = _sen_intercept
mk_test = _mk_test
hamed_rao_mmk = _hamed_rao_mmk
tfpw_test = _tfpw_test
ar1_gls_trend_test = _ar1_gls_trend_test
