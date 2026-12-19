"""seasonprism must reproduce the manuscript modules exactly on the same inputs.

The original functions are pulled out of pipeline/source_modules by AST (the modules
themselves run whole analyses at import, so they cannot simply be imported).
Set SEASONPRISM_MANUSCRIPT_SRC to point elsewhere; tests skip if the folder is missing.
Set SEASONPRISM_DAILY_CACHE to a folder of the project's daily .pkl files to also
run the season checks on real locations.
"""
from __future__ import annotations

import ast
import glob
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import seasonprism as sprism
from seasonprism import climate, features, seasons, spatial, spectral, trends

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("SEASONPRISM_MANUSCRIPT_SRC", HERE.parent / "pipeline" / "source_modules"))
if not SRC.is_dir():
    pytest.skip(f"manuscript modules not found: {SRC}", allow_module_level=True)

TEMP, RAIN, HUM = "temperature_2m_celsius", "precipitation_mm", "relative_humidity"


def _source(stem):
    return next(SRC.glob(f"{stem}*.py")).read_text(encoding="utf-8")


def _extract(stem, names, ns):
    """exec only the named top-level defs/classes of a manuscript module into ``ns``."""
    src = _source(stem)
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            start = (node.decorator_list[0].lineno if node.decorator_list else node.lineno) - 1
            exec(compile("\n".join(lines[start:node.end_lineno]), stem, "exec"), ns)
    missing = set(names) - set(ns)
    assert not missing, f"not found in {stem}: {missing}"
    return ns


def _base_ns():
    from kneed import KneeLocator, find_shape
    from scipy.linalg import cho_factor, cho_solve
    from scipy.optimize import minimize_scalar
    from scipy.spatial.distance import cdist
    from scipy.stats import chi2, norm, rankdata, spearmanr
    from sklearn.cluster import KMeans
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
    from sklearn.preprocessing import StandardScaler
    import itertools, warnings  # noqa: E401
    return dict(np=np, pd=pd, math=math, dataclass=dataclass, KMeans=KMeans, StandardScaler=StandardScaler,
                KneeLocator=KneeLocator, find_shape=find_shape, cho_factor=cho_factor, cho_solve=cho_solve,
                minimize_scalar=minimize_scalar, chi2=chi2, norm=norm, rankdata=rankdata, cdist=cdist,
                spearmanr=spearmanr, silhouette_score=silhouette_score, itertools=itertools, warnings=warnings,
                calinski_harabasz_score=calinski_harabasz_score, davies_bouldin_score=davies_bouldin_score,
                __builtins__=__builtins__)


@pytest.fixture(scope="module")
def m4():  # season discovery (Sections 3-4 file)
    ns = _base_ns()
    ns.update(SECTION4_DAILY_FEATURES=[TEMP, RAIN], SECTION4_MIN_VALID_DAYS=300, SECTION4_MIN_CLUSTER_SIZE=4,
              SECTION4_PROFILE_SMOOTH_DAYS=7,
              SECTION4_EVENTS={k: k for k in climate.EVENTS})
    return _extract("pan_india_sections_joint_trend", [
        "to_365_doy", "circular_phase_mask", "select_optimal_k", "_s3_circular_smooth", "_s3_linear_segments",
        "_s3_circular_raw_run_lengths", "_s3_dynamic_window", "_s3_adaptive_segment_labels",
        "_s4_circular_smooth", "_s4_profile_from_daily", "_s4_select_optimal_k", "_s4_fit_profile",
        "_s4_identify_core_seasons", "_s4_circular_median", "_s4_wrap_diff",
        "_s4_refresh_annual_segment_statistics"], ns)


@pytest.fixture(scope="module")
def m5():  # trend tests
    return _extract("pan_india_temp_rain_all_available_years", [
        "TrendDiagnostics", "_sen_slope", "_sen_intercept", "_mk_s_and_var", "_acf_biased", "_mk_test",
        "_hamed_rao_mmk", "_tfpw_test", "_ar1_gls_trend_test", "analyze_trends"], _base_ns())


@pytest.fixture(scope="module")
def m1():  # feature-space ranking
    ns = _base_ns()
    ns.update(PROFILE_SMOOTH_DAYS=7, KMEANS_SEED=42, KMEANS_N_INIT=10, KMEANS_MAX_ITER=300)
    return _extract("panindia_feature_space_ranker", [
        "circular_smooth", "metric_minmax", "build_feature_spaces", "score_one_location",
        "centered_euclidean_distance", "distance_correlation_from_centered",
        "pairwise_dependence_one_location", "aggregate_pairwise_dependence", "aggregate_rank_table"], ns)


@pytest.fixture(scope="module")
def m6():  # spatial radius
    dcor = pytest.importorskip("dcor")
    from itertools import combinations
    from joblib import Parallel, delayed
    ns = _base_ns()
    ns.update(dcor=dcor, combinations=combinations, Parallel=Parallel, delayed=delayed, EARTH_R_KM=6371.0088,
              NULL_PERCENTILE=95, NULL_DRAWS=2000, NULL_RANDOM_SEED=0, PAIR_RANDOM_SEED=42, N_JOBS=1,
              DIST_BINS_KM=np.arange(0, 2001, 50, dtype=float))
    return _extract("spatial_radius_interpol", [
        "haversine_km", "_exact_sen_slope", "_sen_intercept", "detrend_matrix", "null_threshold",
        "_sample_pairs", "pairwise_dcor_vs_distance", "correlogram", "find_critical_radius"], ns)


@pytest.fixture(scope="module")
def m0():  # FFT
    ns = _base_ns()
    ns["FFT_BANDS"] = spectral.BANDS
    return _extract("parallel_panindia_fft", ["make_daily_series", "extract_amplitude_phase"], ns)


# ----------------------------------------------------------------- synthetic sites
def synthetic_daily(seed, years=range(1981, 2026), kind="monsoon"):
    rng = np.random.default_rng(seed)
    t = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31", freq="D")
    doy = t.day_of_year.to_numpy()
    ang = 2 * np.pi * (doy - 1) / 365.25
    if kind == "monsoon":      # cold Jan, hot May, rains Jul-Sep
        temp = 25 - 9 * np.cos(ang) + 3 * np.sin(2 * ang)
        wet = np.exp(-0.5 * ((doy - 215) / 30) ** 2)
    elif kind == "bimodal":    # weak winter, two rainy seasons
        temp = 27 - 2.5 * np.cos(ang)
        wet = np.exp(-0.5 * ((doy - 170) / 20) ** 2) + 1.3 * np.exp(-0.5 * ((doy - 305) / 22) ** 2)
    else:                      # arid
        temp = 28 - 7 * np.cos(ang)
        wet = 0.15 * np.exp(-0.5 * ((doy - 210) / 25) ** 2)
    temp = temp + 0.02 * (t.year.to_numpy() - years[0]) + rng.normal(0, 1.8, len(t))
    rain = np.where(rng.random(len(t)) < 0.15 + 0.7 * wet, rng.gamma(1.2, 2 + 14 * wet), 0.0)
    hum = 40 + 45 * wet + rng.normal(0, 6, len(t))
    df = pd.DataFrame({"time": t, TEMP: temp, RAIN: rain, HUM: hum})
    drop = rng.random(len(df)) < 0.03          # 3% missing days
    df.loc[drop, [TEMP, RAIN, HUM]] = np.nan
    return df


SITES = [(s, k) for s in (1, 2, 3, 4) for k in ("monsoon", "bimodal", "arid")]


def _assert_seg_equal(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        for key in ("cluster_id", "start_doy", "end_doy", "duration_days"):
            assert x[key] == y[key], key
        np.testing.assert_array_equal(x["indices"], y["indices"])


def _assert_roles_equal(a, b):
    assert a["status"] == b["status"]
    assert a["reason"] == b["reason"]
    np.testing.assert_equal(a["events"], b["events"])
    np.testing.assert_equal(a["diagnostics"], b["diagnostics"])
    np.testing.assert_equal(a["transitions"], b["transitions"])
    np.testing.assert_equal(a["season_segment_stats"], b["season_segment_stats"])


def _check_site(m4, daily):
    prof_o, n_o = m4["_s4_profile_from_daily"](daily)
    prof, n = sprism.climatology(daily, [TEMP, RAIN])
    assert n == n_o
    if prof_o is None:
        assert prof is None
        return
    pd.testing.assert_frame_equal(prof, prof_o)

    k_o, audit = m4["_s4_select_optimal_k"](prof_o)
    fit_o = m4["_s4_fit_profile"](prof_o, k_o, audit.attrs["selected_model"], audit.attrs["selected_scaler"])
    fit = sprism.discover(prof, [TEMP, RAIN])
    assert fit["k"] == k_o
    np.testing.assert_allclose(fit["k_diagnostics"]["inertia"], audit["inertia"], rtol=0, atol=0)
    if k_o is None:
        return
    np.testing.assert_array_equal(fit["raw_labels"], fit_o["raw_labels"])
    np.testing.assert_array_equal(fit["labels"], fit_o["labels"])
    for key in ("dynamic_window_days", "chronological_segment_count", "merge_iterations"):
        assert fit[key] == fit_o[key], key
    _assert_seg_equal(fit["segments"], fit_o["segments"])

    _assert_roles_equal(sprism.core_seasons(prof, fit, TEMP, RAIN), m4["_s4_identify_core_seasons"](prof_o, fit_o))
    base = {"mean": 4.0, "std": 1.5, "n": 45, "annual_rain_total_mm": 900.0}
    _assert_roles_equal(sprism.core_seasons(prof, fit, TEMP, RAIN, rainfall_baseline=base),
                        m4["_s4_identify_core_seasons"](prof_o, fit_o, rainfall_baseline=base))

    # one annual fit, with observed-value refresh (the per-year path)
    year = daily.loc[daily["time"].dt.year.eq(2003)]
    fy, fy_o = climate.refresh_observed(fit, year), m4["_s4_refresh_annual_segment_statistics"](fit_o, year)
    _assert_roles_equal(sprism.core_seasons(prof, fy, TEMP, RAIN), m4["_s4_identify_core_seasons"](prof_o, fy_o))


@pytest.mark.parametrize("seed,kind", SITES)
def test_seasons_synthetic(m4, seed, kind):
    _check_site(m4, synthetic_daily(seed, kind=kind))


CACHE = os.environ.get("SEASONPRISM_DAILY_CACHE")
REAL = sorted(glob.glob(os.path.join(CACHE, "*.pkl")))[:: max(1, len(glob.glob(os.path.join(CACHE, "*.pkl"))) // 40)] if CACHE else []


@pytest.mark.skipif(not REAL, reason="SEASONPRISM_DAILY_CACHE not set")
@pytest.mark.parametrize("path", REAL, ids=[Path(p).stem for p in REAL])
def test_seasons_real(m4, path):
    d = pd.read_pickle(path)
    if "time" not in d.columns:
        d = d.reset_index().rename(columns={d.index.name or "index": "time"})
    d = d.loc[pd.to_datetime(d["time"]).dt.year.between(1981, 2025)]
    _check_site(m4, d)


def test_segment_labels_matches_s3(m4):
    rng = np.random.default_rng(0)
    for _ in range(30):  # noisy random label sequences stress the merge loop
        k = int(rng.integers(2, 7))
        raw = np.repeat(rng.integers(0, k, 40), rng.integers(1, 20, 40))[:365]
        raw = np.pad(raw, (0, 365 - raw.size), mode="edge")
        try:
            o = m4["_s3_adaptive_segment_labels"](raw, np.zeros(365), np.zeros(365))
        except RuntimeError:
            with pytest.raises(RuntimeError):
                sprism.segment_labels(raw)
            continue
        p = sprism.segment_labels(raw)
        np.testing.assert_array_equal(p["labels"], o["labels"])
        assert p["merge_iterations"] == o["merge_iterations"]
        assert p["chronological_segment_count"] == o["chronological_segment_count"]
        _assert_seg_equal(p["segments"], o["segments"])


def test_circular_helpers(m4):
    rng = np.random.default_rng(1)
    for _ in range(50):
        v = rng.integers(1, 366, 30)
        assert sprism.circular_median(v) == m4["_s4_circular_median"](v)
        a, b = float(rng.integers(1, 366)), float(rng.integers(1, 366))
        assert sprism.wrap_diff(a, b) == m4["_s4_wrap_diff"](a, b)
        np.testing.assert_array_equal(sprism.circular_phase_mask(a, b, np.arange(1, 366)),
                                      m4["circular_phase_mask"](a, b, np.arange(1, 366)))


# ----------------------------------------------------------------- trends
@pytest.mark.parametrize("seed", range(8))
def test_trends(m5, seed):
    rng = np.random.default_rng(seed)
    years = np.arange(1981, 2026)
    y = 0.03 * (years - 1981) + rng.normal(0, 0.4, years.size)
    for a in range(1, years.size):  # AR(1) noise
        y[a] += 0.4 * (y[a - 1] - 0.03 * (years[a - 1] - 1981))
    d, d_o = trends.analyze_trends(y, years), m5["analyze_trends"](y, years)
    pd.testing.assert_frame_equal(d.estimates, d_o.estimates)
    pd.testing.assert_frame_equal(d.tests, d_o.tests)
    keep = rng.random(years.size) > 0.1  # gappy record for GLS
    np.testing.assert_equal(trends.ar1_gls_trend_test(y[keep], years[keep]),
                            m5["_ar1_gls_trend_test"](y[keep], years[keep]))


# ----------------------------------------------------------------- feature ranking
def test_feature_ranking(m1):
    profs = [sprism.climatology(synthetic_daily(s, kind=k), [TEMP, RAIN, HUM])[0] for s, k in SITES[:4]]
    spaces = m1["build_feature_spaces"]([TEMP, RAIN, HUM])
    new, old = [], []
    for i, p in enumerate(profs):
        a = sprism.score_feature_spaces(p, [TEMP, RAIN, HUM], name=f"L{i}")
        b = m1["score_one_location"](f"L{i}", p, spaces, tuple(range(2, 9)), 4)
        pd.testing.assert_frame_equal(a, b)
        new.append(sprism.pairwise_dependence(p, [TEMP, RAIN, HUM], name=f"L{i}"))
        old.append(m1["pairwise_dependence_one_location"](f"L{i}", p, [TEMP, RAIN, HUM]))
        pd.testing.assert_frame_equal(new[-1], old[-1])
    pd.testing.assert_frame_equal(sprism.rank_feature_spaces([sprism.score_feature_spaces(p, name=f"L{i}") for i, p in enumerate(profs)], 4),
                                  m1["aggregate_rank_table"]([m1["score_one_location"](f"L{i}", p, spaces, tuple(range(2, 9)), 4) for i, p in enumerate(profs)], 4))
    summary_old = m1["aggregate_pairwise_dependence"](old, 4).drop(columns=["sample_size_requested", "profile_basis", "interpretation"])
    pd.testing.assert_frame_equal(sprism.summarise_dependence(new), summary_old)


# ----------------------------------------------------------------- spatial radius
def test_spatial(m6):
    import dcor
    rng = np.random.default_rng(3)
    n, years = 60, list(range(1981, 2026))
    lat, lon = rng.uniform(8, 32, n), rng.uniform(70, 92, n)
    common = rng.normal(0, 1, len(years))
    w = np.exp(-np.hypot(lat - 20, lon - 80) / 6)[:, None]
    annual = pd.DataFrame(25 + 0.02 * np.arange(len(years)) + w * common + rng.normal(0, 1, (n, len(years))),
                          index=[f"s{i}" for i in range(n)], columns=years)
    pd.testing.assert_frame_equal(spatial.detrend(annual), m6["detrend_matrix"](annual))

    thr, thr_o = spatial.null_threshold(len(years)), m6["null_threshold"](len(years))
    assert thr == pytest.approx(thr_o, rel=0, abs=1e-12)

    resid = spatial.detrend(annual)
    meta = pd.DataFrame({"lat": lat, "long": lon}, index=annual.index)
    for max_pairs in (None, 500):
        p = spatial.pairwise_dcor_vs_distance(resid, lat, lon, max_pairs=max_pairs)
        p_o = m6["pairwise_dcor_vs_distance"](resid, meta, max_pairs=max_pairs, seed=42, n_jobs=1)
        np.testing.assert_array_equal(p["distance_km"].to_numpy(), p_o["distance_km"].to_numpy())
        np.testing.assert_allclose(p["dcor"].to_numpy(), p_o["dcor"].to_numpy(), rtol=0, atol=1e-12)
        c, c_o = spatial.correlogram(p), m6["correlogram"](p_o)
        np.testing.assert_allclose(c["mean"], c_o["mean"], atol=1e-12)
        assert spatial.critical_radius(c, thr) == m6["find_critical_radius"](c_o, thr_o) or (
            math.isnan(spatial.critical_radius(c, thr)) and math.isnan(m6["find_critical_radius"](c_o, thr_o)))
    x, y = rng.normal(size=45), rng.normal(size=45)
    assert features.distance_correlation(x, y) == pytest.approx(float(dcor.distance_correlation(x, y)), abs=1e-12)


# ----------------------------------------------------------------- FFT
@pytest.mark.parametrize("seed", range(3))
def test_spectral(m0, seed):
    d = synthetic_daily(seed).dropna()
    for col, var in ((TEMP, "temp"), (RAIN, "rain")):
        old = m0["extract_amplitude_phase"](m0["make_daily_series"](d, "time", col, var), var)
        new = spectral.amplitude_phase(spectral.fill_daily(d.set_index("time")[col]), prefix=f"{var}_")
        assert new == old
