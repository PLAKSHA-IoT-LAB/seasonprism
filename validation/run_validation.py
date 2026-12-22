"""Compute every number the validation report shows, using only the installed package.

    python run_validation.py                       # all stages, local default paths
    python run_validation.py --stage pooled annual # selected stages
    python run_validation.py --cache /path/_daily_cache --locations /path/pan_india_locations.csv

Results go to ./results/ (CSV). The report notebook only reads them, so the slow
stages (``annual`` ~1 h on 10 cores) run once.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one BLAS thread per worker: no oversubscription
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import re
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import seasonprism as sprism
from seasonprism import spatial
from seasonprism.seasons import circular_smooth, segment_labels, select_optimal_k

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # Meteo Work/
TEMP, DEW, RAIN = "temperature_2m_celsius", "dew_point_2m_celsius", "precipitation_mm"
YEARS = range(1981, 2026)
EVENTS = ("winter_start", "winter_end", "summer_start", "summer_end", "monsoon_start", "monsoon_end")
OUT = HERE / "results"

ARGS = None  # set in main, inherited by workers through the initializer


# ------------------------------------------------------------------ helpers
def _init(args):
    global ARGS
    ARGS = args


def coords_from_name(name):
    m = re.search(r"_(\d+)_(\d+)([NS])_(\d+)_(\d+)([EW])$", name)
    lat = float(f"{m[1]}.{m[2]}") * (1 if m[3] == "N" else -1)
    lon = float(f"{m[4]}.{m[5]}") * (1 if m[6] == "E" else -1)
    return lat, lon


def load(name):
    d = pd.read_pickle(Path(ARGS.cache) / f"{name}.pkl")
    if "time" not in d.columns:
        d = d.reset_index().rename(columns={d.index.name or "index": "time"})
    d["time"] = pd.to_datetime(d["time"])
    return d.loc[d["time"].dt.year.between(YEARS[0], YEARS[-1])].reset_index(drop=True)


def temp_rain(d):
    return d[["time", TEMP, RAIN]].dropna().reset_index(drop=True)


def roles_row(prof, fit, prefix=""):
    """Flatten discover + core_seasons output into one row."""
    row = {f"{prefix}k": fit["k"], f"{prefix}status": fit["status"]}
    if fit["k"] is None:
        return row
    roles = sprism.core_seasons(prof, fit, TEMP, RAIN)
    row.update({f"{prefix}segments": fit["chronological_segment_count"],
                f"{prefix}window_days": fit["dynamic_window_days"],
                f"{prefix}roles_status": roles["status"]})
    for s in ("winter", "summer", "monsoon"):
        row[f"{prefix}{s}_identified"] = bool(roles["identified"][s])
    for e in EVENTS:
        row[f"{prefix}{e}"] = roles["events"][e]
    for p in ("pre_monsoon", "post_monsoon"):
        t = roles["transitions"].get(p, {}) or {}
        ok = bool(t.get("exists", False))
        row[f"{prefix}{p}_start"] = t.get("start_doy", np.nan) if ok else np.nan
        row[f"{prefix}{p}_end"] = t.get("end_doy", np.nan) if ok else np.nan
        row[f"{prefix}{p}_class"] = t.get("classification", "not_identified") if ok else "not_identified"
    return row


def discover_variant(profile, features, *, seed=42, smooth_days=7):
    """``sprism.discover`` with a different KMeans seed / smoothing (robustness checks only)."""
    raw = profile[features].to_numpy(float)
    sm = np.column_stack([circular_smooth(raw[:, j], smooth_days) for j in range(raw.shape[1])])
    sel = select_optimal_k(sm, k_values=range(2, 9), min_cluster_size=4, min_cluster_size_floor=4,
                           min_cluster_fraction=0.0, scale=True, random_state=seed, n_init=10, max_iter=300)
    out = {"status": sel["status"], "k": sel["selected_k"], "features": features}
    if sel["selected_k"] is None:
        return out
    seg = segment_labels(np.asarray(sel["model"].labels_, dtype=int))
    for s in seg["segments"]:
        for j, f in enumerate(features):
            v = raw[s["indices"], j]
            s[f"median_{f}"], s[f"mean_{f}"], s[f"sum_{f}"] = float(np.median(v)), float(np.mean(v)), float(np.sum(v))
    out.update(seg)
    return out


def segment_starts(fit):
    """Circular boundary DOYs (start of each chronological segment)."""
    if fit.get("k") is None:
        return np.array([])
    segs = fit["segments"]
    starts = [s["start_doy"] for s in segs]
    if len(segs) > 1 and segs[0]["cluster_id"] == segs[-1]["cluster_id"]:
        starts = starts[1:]  # first and last linear runs are one circular segment
    return np.asarray(starts, dtype=float)


def circ_dist(a, b):
    return np.abs((np.asarray(a, float) - np.asarray(b, float) + 182.5) % 365.0 - 182.5)


# ------------------------------------------------------------------ stage: pooled
def pooled_one(name):
    t0 = time.perf_counter()
    d = load(name)
    tr = temp_rain(d)
    prof, n = sprism.climatology(tr, [TEMP, RAIN])
    lat, lon = coords_from_name(name)
    row = {"name": name, "lat": lat, "lon": lon, "valid_doys": n}
    if prof is not None:
        row.update(roles_row(prof, sprism.discover(prof, [TEMP, RAIN])))
    row["seconds"] = time.perf_counter() - t0
    # annual values, manuscript Module 6 rule: >=90% of calendar days present
    annual = []
    d["Year"] = d["time"].dt.year
    for y in YEARS:
        yd = d.loc[d["Year"].eq(y)]
        cal = 366 if pd.Timestamp(y, 12, 31).dayofyear == 366 else 365
        tv, rv = yd[TEMP].dropna(), yd[RAIN].dropna()
        annual.append({"name": name, "year": y,
                       "temp_mean": float(tv.mean()) if len(tv) / cal >= 0.90 else np.nan,
                       "rain_total": float(rv.sum()) if len(rv) / cal >= 0.90 else np.nan,
                       "temp_days": len(tv), "rain_days": len(rv), "calendar_days": cal})
    return row, annual


# ------------------------------------------------------------------ stage: annual
def annual_one(name):
    tr = temp_rain(load(name))
    tr["Year"] = tr["time"].dt.year
    rows = []
    for y in YEARS:
        yd = tr.loc[tr["Year"].eq(y)].drop(columns="Year")
        row = {"name": name, "year": y}
        prof, n = sprism.climatology(yd, [TEMP, RAIN])
        row["valid_doys"] = n
        if prof is not None:
            fit = sprism.discover(prof, [TEMP, RAIN])
            if fit["k"] is not None:
                fit = sprism.refresh_observed(fit, yd)
                roles = sprism.core_seasons(prof, fit, TEMP, RAIN,
                                        rainfall_baseline={"annual_rain_total_mm": float(yd[RAIN].sum())})
                row.update({"k": fit["k"], "segments": fit["chronological_segment_count"]})
                row.update({e: roles["events"][e] for e in EVENTS})
                for s in ("winter", "summer", "monsoon"):
                    row[f"{s}_identified"] = bool(roles["identified"][s])
        rows.append(row)
    return rows


def boundary_trend(doys, years):
    """Manuscript _s4_trend_one: unwrap around circular median; confirm only if MMK AND TFPW p<0.05."""
    a = pd.DataFrame({"year": years, "doy": doys}).dropna().sort_values("year")
    out = {"n_years": len(a), "mmk_p": np.nan, "tfpw_p": np.nan, "sen_days_per_decade": np.nan, "joint": False}
    if len(a) < 15:
        return out
    ref = sprism.circular_median(a["doy"])
    y = ref + np.array([sprism.wrap_diff(v, ref) for v in a["doy"]])
    yrs = a["year"].to_numpy(float)
    regular = bool(np.all(np.diff(yrs) == 1))
    diag = sprism.analyze_trends(y, time=yrs, alpha=0.05, bootstrap_reps=0, random_state=42,
                             require_regular_spacing=regular)
    out["sen_days_per_decade"] = float(diag.estimates.loc["sen_slope_original", "estimate"]) * 10
    if regular:
        out["mmk_p"] = float(diag.tests.loc["Modified Mann-Kendall (Hamed-Rao)", "p_value"])
        out["tfpw_p"] = float(diag.tests.loc["Trend-free pre-whitening MK (TFPW-MK)", "p_value"])
        out["joint"] = bool(out["mmk_p"] < 0.05 and out["tfpw_p"] < 0.05)
    return out


# ------------------------------------------------------------------ stage: features
def features_one(name):
    d = load(name)
    prof, _ = sprism.climatology(d[["time", TEMP, DEW, RAIN]].dropna(), [TEMP, DEW, RAIN])
    if prof is None:
        return None
    return sprism.score_feature_spaces(prof, [DEW, RAIN, TEMP], name=name)  # alphabetical, as Module 1 names spaces


def maximin_sample(names, n, seed_index=0):
    """Deterministic farthest-point sample (the manuscript also used a spatial maximin sample)."""
    xy = np.radians(np.array([coords_from_name(x) for x in names]))
    chosen = [seed_index]
    dmin = np.full(len(names), np.inf)
    for _ in range(n - 1):
        lat0, lon0 = xy[chosen[-1]]
        d = np.arccos(np.clip(np.sin(xy[:, 0]) * np.sin(lat0) + np.cos(xy[:, 0]) * np.cos(lat0) * np.cos(xy[:, 1] - lon0), -1, 1))
        dmin = np.minimum(dmin, d)
        chosen.append(int(np.argmax(dmin)))
    return [names[i] for i in chosen]


# ------------------------------------------------------------------ stage: robust
def robust_one(name):
    """How much do the seasons move when nothing real has changed?"""
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    tr = temp_rain(load(name))
    base_prof, _ = sprism.climatology(tr, [TEMP, RAIN])
    if base_prof is None:
        return []
    base = sprism.discover(base_prof, [TEMP, RAIN])
    if base["k"] is None:
        return []
    base_roles = sprism.core_seasons(base_prof, base, TEMP, RAIN)
    b_starts = segment_starts(base)

    def compare(label, prof, fit):
        r = {"name": name, "scenario": label, "k": fit.get("k")}
        if fit.get("k") is None or prof is None:
            r["failed"] = True
            return r
        roles = sprism.core_seasons(prof, fit, TEMP, RAIN)
        r.update({"failed": False, "same_segment_count": fit["chronological_segment_count"] == base["chronological_segment_count"],
                  "segments": fit["chronological_segment_count"], "base_segments": base["chronological_segment_count"]})
        s = segment_starts(fit)
        r["median_boundary_shift_days"] = float(np.median([circ_dist(x, s).min() for x in b_starts])) if len(s) and len(b_starts) else np.nan
        for e in ("winter_start", "winter_end", "monsoon_start", "monsoon_end"):
            r[f"{e}_shift_days"] = float(circ_dist(roles["events"][e], base_roles["events"][e])) \
                if np.isfinite(roles["events"][e]) and np.isfinite(base_roles["events"][e]) else np.nan
        return r

    rows = []
    for seed in (0, 1, 2, 3, 4):
        rows.append(compare(f"kmeans_seed_{seed}", base_prof, discover_variant(base_prof, [TEMP, RAIN], seed=seed)))
    for w in (5, 9, 11):
        rows.append(compare(f"smoothing_{w}d", base_prof, discover_variant(base_prof, [TEMP, RAIN], smooth_days=w)))
    for frac in (0.1, 0.3, 0.5):
        keep = rng.random(len(tr)) >= frac
        p, _ = sprism.climatology(tr.loc[keep], [TEMP, RAIN])
        rows.append(compare(f"drop_{int(frac * 100)}pct_days", p, sprism.discover(p, [TEMP, RAIN]) if p is not None else {"k": None}))
    # whole-month gaps: remove one random calendar month in 30% of years
    years = tr["time"].dt.year.to_numpy()
    months = tr["time"].dt.month.to_numpy()
    gap = np.zeros(len(tr), bool)
    for y in np.unique(years):
        if rng.random() < 0.3:
            gap |= (years == y) & (months == rng.integers(1, 13))
    p, _ = sprism.climatology(tr.loc[~gap], [TEMP, RAIN])
    rows.append(compare("month_gaps_30pct_years", p, sprism.discover(p, [TEMP, RAIN]) if p is not None else {"k": None}))
    for lo, hi in ((1981, 2002), (2003, 2025)):
        p, _ = sprism.climatology(tr.loc[(years >= lo) & (years <= hi)], [TEMP, RAIN])
        rows.append(compare(f"years_{lo}_{hi}", p, sprism.discover(p, [TEMP, RAIN]) if p is not None else {"k": None}))
    return rows


# ------------------------------------------------------------------ stage: synthetic
def synthetic_site(seed, n_seg, separation, ramp_days, jitter_days, missing, n_vars, years, min_len=40):
    """Daily series with planted seasons. Returns (daily frame, true boundary DOYs, variable names).

    Each season has its own mean vector (``separation`` x daily-noise sd apart); seasons
    blend linearly over ``ramp_days``; each year's boundaries move by up to +/-``jitter_days``;
    daily weather is AR(1) noise with sd 1; ``missing`` of days are deleted at random.
    """
    rng = np.random.default_rng(seed)
    while True:  # random circular boundaries; every season >= 40 days, or exactly one short one
        b = np.sort(rng.choice(np.arange(1, 366), n_seg, replace=False))
        lens = np.diff(np.r_[b, b[0] + 365])
        if min_len >= 40 and lens.min() >= 40:
            break
        if min_len < 40 and min_len <= lens.min() <= min_len + 10 and np.sort(lens)[1] >= 40:
            break
    centers = []
    for i in range(n_seg):  # adjacent seasons must differ; a season may recur non-adjacently
        while True:
            c = rng.normal(0, 1, n_vars)
            c = c / np.linalg.norm(c) * separation * rng.uniform(0.7, 1.3)
            if i == 0 or np.linalg.norm(c - centers[-1]) > separation * 0.8:
                if i < n_seg - 1 or np.linalg.norm(c - centers[0]) > separation * 0.8:
                    break
        centers.append(c)
    centers = np.array(centers)
    names = [f"var{j}" for j in range(n_vars)]
    frames, t0 = [], pd.Timestamp("1981-01-01")
    for yi in range(years):
        t = pd.date_range(t0 + pd.DateOffset(years=yi), periods=365, freq="D")
        doy = np.arange(1, 366)
        bj = b + rng.integers(-jitter_days, jitter_days + 1, n_seg)  # this year's boundaries (sorted, gaps >= 40 d)
        season = (np.searchsorted(bj, doy, side="right") - 1) % n_seg  # days before bj[0] belong to the last season
        step = centers[season]
        # a circular moving average turns each step into a linear ramp of ramp_days
        x = np.column_stack([circular_smooth(step[:, j], ramp_days) for j in range(n_vars)])
        noise = np.zeros((365, n_vars))
        e = rng.normal(0, 1, (365, n_vars))
        for k in range(1, 365):  # AR(1) daily weather noise, sd 1
            noise[k] = 0.6 * noise[k - 1] + 0.8 * e[k]
        f = pd.DataFrame(x + noise, columns=names)
        f.insert(0, "time", t)
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df.loc[rng.random(len(df)) < missing, names] = np.nan
    return df, np.sort(b).astype(float), names


SYN_CASES = [  # (label, separation in daily-noise sd, ramp days, jitter, missing fraction, years, shortest season)
    ("clear seasons", 2.0, 10, 3, 0.03, 45, 40),
    ("weak contrast (0.5 sd)", 0.5, 10, 3, 0.03, 45, 40),
    ("very weak contrast (0.25 sd)", 0.25, 10, 3, 0.03, 45, 40),
    ("near-invisible contrast (0.15 sd)", 0.15, 10, 3, 0.03, 45, 40),
    ("slow 30-day transitions", 2.0, 30, 3, 0.03, 45, 40),
    ("boundaries wander +/-10 d a year", 2.0, 10, 10, 0.03, 45, 40),
    ("40% of days missing", 2.0, 10, 3, 0.40, 45, 40),
    ("only 3 years of data", 2.0, 10, 3, 0.03, 3, 40),
    ("one season only 15-25 days long", 2.0, 10, 3, 0.03, 45, 15),
]


def synthetic_one(task):
    seed, case, n_seg, n_vars = task
    label, sep, ramp, jit, miss, years, min_len = case
    df, truth, names = synthetic_site(seed, n_seg, sep, ramp, jit, miss, n_vars, years, min_len)
    prof, _ = sprism.climatology(df, names)
    fit = sprism.discover(prof, names)
    found = segment_starts(fit)
    row = {"seed": seed, "case": label, "true_seasons": n_seg, "n_vars": n_vars, "k": fit["k"],
           "found_seasons": len(found) if fit["k"] is not None else np.nan}
    if len(found):
        err = [circ_dist(x, found).min() for x in truth]
        row.update({"median_abs_boundary_error_days": float(np.median(err)),
                    "max_abs_boundary_error_days": float(np.max(err)),
                    "boundaries_within_7d_pct": 100 * float(np.mean(np.array(err) <= 7))})
    return row


# ------------------------------------------------------------------ stage: cycle_synthetic
def plant_seasons(rng, n_seg, n_vars, separation, min_len=40):
    """Season start slots (1..365) and mean vectors: the same rules as ``synthetic_site``."""
    while True:
        b = np.sort(rng.choice(np.arange(1, 366), n_seg, replace=False))
        if np.diff(np.r_[b, b[0] + 365]).min() >= min_len:
            break
    centers = []
    for i in range(n_seg):
        while True:
            c = rng.normal(0, 1, n_vars)
            c = c / np.linalg.norm(c) * separation * rng.uniform(0.7, 1.3)
            if i == 0 or np.linalg.norm(c - centers[-1]) > separation * 0.8:
                if i < n_seg - 1 or np.linalg.norm(c - centers[0]) > separation * 0.8:
                    break
        centers.append(c)
    return b, np.array(centers)


def synthetic_cycle_site(seed, n_seg, n_vars, period_days, step, n_cycles, length_spread=0.0,
                         separation=2.0, ramp_slots=10, jitter_slots=3, missing=0.03):
    """Planted seasons inside a non-yearly cycle. Returns (frame indexed by time, true start slots, cycle starts).

    Positions inside each cycle are the package's 365 slots, so the season rules match the yearly
    simulation (seasons >= 40 slots, jitter +/-3 slots per cycle, 10-slot ramps). Cycle lengths are
    ``period_days`` x U(1 - spread, 1 + spread); spread 0 = a strictly regular cycle. Noise is one
    AR(1) series over all samples (phi 0.6, SD 1); ``missing`` of the samples are deleted.
    """
    rng = np.random.default_rng(seed)
    b, centers = plant_seasons(rng, n_seg, n_vars, separation)
    t0 = pd.Timestamp("1750-01-01") + pd.Timedelta(days=float(rng.uniform(0, period_days)))  # phase not on the grid
    lengths = period_days * rng.uniform(1 - length_spread, 1 + length_spread, n_cycles)
    starts = t0 + pd.to_timedelta(np.r_[0, np.cumsum(lengths)], unit="D")
    times = pd.date_range(pd.Timestamp("1750-01-01"), starts[-1] + pd.Timedelta(days=period_days / 3), freq=step)
    signal = np.empty((n_cycles, 365, n_vars))
    slots = np.arange(1, 366)
    for i in range(n_cycles):
        bj = b + rng.integers(-jitter_slots, jitter_slots + 1, n_seg)
        step_means = centers[(np.searchsorted(bj, slots, side="right") - 1) % n_seg]
        signal[i] = np.column_stack([circular_smooth(step_means[:, j], ramp_slots) for j in range(n_vars)])
    ci = starts.searchsorted(times, side="right") - 1
    inside = (ci >= 0) & (ci < n_cycles)
    x = np.zeros((len(times), n_vars))  # outside the planted cycles: noise only (unfinished cycles at the ends)
    c = ci[inside]
    frac = np.asarray((times[inside] - starts[c]) / (starts[c + 1] - starts[c]), float)
    x[inside] = signal[c, np.minimum((frac * 365).astype(int), 364)]
    e = rng.normal(0, 1, x.shape)
    for k in range(1, len(x)):
        e[k] = 0.6 * e[k - 1] + 0.8 * e[k]
    e[0] = 0.0
    names = [f"var{j}" for j in range(n_vars)]
    df = pd.DataFrame(x + e, index=times, columns=names)
    df[rng.random(len(df)) < missing] = np.nan
    return df, b.astype(float), starts


CYCLE_CASES = [  # (label, period days, time step, cycles, length spread, how the cycle is given)
    ("day cycle, hourly data, period given (1 d)", 1.0, "h", 730, 0.0, "period"),
    ("day cycle, hourly data, period by FFT", 1.0, "h", 730, 0.0, "fft"),
    ("week cycle, hourly data, period by FFT", 7.0, "h", 156, 0.0, "fft"),
    ("lunar month (29.53 d), daily data, period by FFT", 29.53, "D", 124, 0.0, "fft"),
    ("half year (182.6 d), daily data, period by FFT", 182.6, "D", 90, 0.0, "fft"),
    ("irregular ~11-yr cycle (8.8-13.2 yr), monthly data, user gives boundaries", 4018.0, "MS", 22, 0.2, "boundaries"),
    ("irregular ~11-yr cycle (8.8-13.2 yr), monthly data, boundaries auto-detected", 4018.0, "MS", 22, 0.2, "auto"),
]


def cycle_synthetic_one(task):
    seed, case, n_seg, n_vars = task
    label, P, step, n_cyc, spread, how = case
    df, truth, starts = synthetic_cycle_site(seed, n_seg, n_vars, P, step, n_cyc, spread)
    names = list(df.columns)
    kw = {"period": {"period_days": P, "fixed": True}, "fft": {"fixed": True},
          "boundaries": {"boundaries": starts}, "auto": {}}[how]
    row = {"seed": seed, "case": label, "true_seasons": n_seg, "n_vars": n_vars, "period_true_days": P}
    try:
        out, info = sprism.prepare_cycle(df, names[0], **kw)
    except ValueError as exc:
        return {**row, "error": str(exc)}
    row.update(period_found_days=info["period_days"], route=info["route"])
    if info["route"] != "cycle":
        return row
    prof, _ = sprism.climatology(out, names, min_valid_doys=info["min_valid_doys"])
    fit = sprism.discover(prof, names)
    found = segment_starts(fit)
    row.update(k=fit["k"], found_seasons=len(found) if fit["k"] is not None else np.nan)
    if not len(found):
        return row
    # the fold starts wherever its boundaries fall; express the planted starts in the fold's slots
    fb, starts = pd.DatetimeIndex(info["boundaries"]).as_unit("ns"), starts.as_unit("ns")  # one time unit for both
    j = np.clip(starts.searchsorted(fb, side="right") - 1, 0, len(starts) - 2)
    ph = np.asarray((fb - starts[j]) / (starts[j + 1] - starts[j]), float) * 365
    offset = np.angle(np.exp(2j * np.pi * ph / 365).mean()) % (2 * np.pi) / (2 * np.pi) * 365
    err = np.array([circ_dist((t - offset) % 365, found).min() for t in truth])
    step_slots = 365 * (pd.Timedelta(1, step) if step != "MS" else pd.Timedelta(days=30.44)) / pd.Timedelta(days=P)
    tol = max(7.0, float(step_slots))
    row.update({"median_abs_boundary_error_slots": float(np.median(err)),
                "median_abs_boundary_error_days": float(np.median(err)) * P / 365,
                "max_abs_boundary_error_slots": float(err.max()),
                "one_time_step_slots": float(step_slots),
                "boundaries_within_tol_pct": 100 * float(np.mean(err <= tol))})
    return row


# ------------------------------------------------------------------ stage: mohali
MOHALI_SPACES = {
    "A  temperature + rain": ["temperature_2m", "precipitation"],
    "B  temperature + low cloud + rain": ["temperature_2m", "cloud_cover_low", "precipitation"],
    "C  dew point + rain + soil temperature": ["dew_point_2m", "precipitation", "soil_temperature_0_to_7cm"],
    "D  soil moisture + rain": ["soil_moisture_0_to_7cm", "precipitation"],
    "E  humidity + wind": ["relative_humidity_2m", "wind_speed_10m"],
}


def load_mohali(path):
    raw = pd.read_csv(path, skiprows=3)
    raw.columns = [re.sub(r"\s*\(.*\)$", "", c) for c in raw.columns]
    # unix seconds (UTC); the file header says utc_offset 19800 s, i.e. IST
    raw["time"] = pd.to_datetime(raw["time"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return raw.loc[raw["time"].dt.year.between(1981, 2025)]


def run_mohali(path):
    raw = load_mohali(path)
    daily = sprism.to_daily(raw, "time", sum_cols=["precipitation", "snowfall"])
    rows, segs = [], []
    for label, feats in MOHALI_SPACES.items():
        prof, _ = sprism.climatology(daily[["time", *feats]].dropna(), feats)
        fit = sprism.discover(prof, feats)
        rows.append({"space": label, "k": fit["k"], "segments": fit.get("chronological_segment_count"),
                     "window_days": fit.get("dynamic_window_days")})
        if fit["k"] is not None:
            lab = np.asarray(fit["labels"])
            for doy in range(365):
                segs.append({"space": label, "doy": doy + 1, "cluster": int(lab[doy])})
    return pd.DataFrame(rows), pd.DataFrame(segs)


# ------------------------------------------------------------------ any cycle (0.2.0)
CYCLE_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "soil_temperature_0_to_7cm"]


def run_cycles(mohali_path, sunspot_dir):
    """The any-cycle route on real data: which route each run takes, and the daily cycle's 'seasons of the day'."""
    hourly = load_mohali(mohali_path).set_index("time")[CYCLE_VARS].astype(float)
    runs = [("Mohali hourly, 45 years", "period by FFT", hourly, {}),
            ("Mohali hourly, 45 years", "user gives 1 day (fixed 24 h cut)", hourly, {"period_days": 1.0, "fixed": True}),
            ("Mohali hourly, 2024 only", "period by FFT", hourly.loc["2024"], {})]
    routing, keep = [], None
    for data_label, how, d, kw in runs:
        t = time.perf_counter()
        out, info = sprism.prepare_cycle(d, "temperature_2m", **kw)
        row = {"data": data_label, "period from": how, "route": info["route"],
               "period_days": round(info["period_days"], 3), "peak_to_floor": info["peak_ratio"] and round(info["peak_ratio"], 1)}
        if info["route"] == "cycle":
            prof, _ = sprism.climatology(out, CYCLE_VARS, min_valid_doys=info["min_valid_doys"])
            fit = sprism.discover(prof, CYCLE_VARS)
            row.update(complete_cycles=len(info["boundaries"]) - 1, k=fit["k"], seasons=fit.get("chronological_segment_count"))
            if keep is None and kw:
                keep = prof, fit, info
        row["seconds"] = round(time.perf_counter() - t, 1)
        routing.append(row)
    monthly = Path(sunspot_dir) / "data/monthly.csv"
    if monthly.exists():
        ssn = pd.read_csv(monthly, index_col=0, parse_dates=True)["ssn"]
        period, ratio, _ = sprism.dominant_period(ssn)
        routing.append({"data": "Sunspot number, monthly, 1749-2025", "period from": "period by FFT",
                        "route": "cycle", "period_days": round(period, 1), "peak_to_floor": round(ratio, 1)})
    prof, fit, info = keep
    summary, dates = sprism.season_times(fit, info["boundaries"])
    clock = lambda s: s.dt.hour + s.dt.minute / 60
    dates["start_clock"], dates["end_clock"] = clock(dates.start), clock(dates.end)
    med = dates.groupby("season")[["start_clock", "end_clock"]].median().round(2).reset_index()
    means = pd.DataFrame([{f"mean_{v}": round(s[f"mean_{v}"], 2) for v in CYCLE_VARS} for s in fit["segments"]])
    seasons = pd.concat([summary, means], axis=1).merge(med, on="season")
    bounds = pd.DataFrame({"boundary": info["boundaries"]})
    return pd.DataFrame(routing), seasons, prof.reset_index(), bounds


# ------------------------------------------------------------------ main
def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "Ideas_2_Sandeep/outputs_1000/_daily_cache"))
    ap.add_argument("--locations", default=str(ROOT / "pan_india_locations.csv"))
    ap.add_argument("--mohali", default=str(ROOT / "Ideas_2_Sandeep/datas/sas_nagar_1981_2025_ext.csv"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--stage", nargs="*", default=["pooled", "trends", "spatial", "features", "synthetic",
                                                   "robust", "mohali", "annual", "cycles", "cycle_synthetic"])
    ap.add_argument("--sunspot", default=str(HERE.parent / "examples" / "sunspot"))
    ARGS = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    names = sorted(p.stem for p in Path(ARGS.cache).glob("*.pkl"))
    print(f"{len(names)} locations, {ARGS.workers} workers, stages {ARGS.stage}", flush=True)
    pool = lambda: Pool(ARGS.workers, initializer=_init, initargs=(ARGS,))

    if "pooled" in ARGS.stage:
        t = time.perf_counter()
        with pool() as p:
            res = p.map(pooled_one, names, chunksize=4)
        pd.DataFrame([r for r, _ in res]).to_csv(OUT / "pooled_seasons.csv", index=False)
        pd.DataFrame([a for _, al in res for a in al]).to_csv(OUT / "annual_values.csv", index=False)
        print(f"pooled: {time.perf_counter() - t:.0f}s", flush=True)

    if "trends" in ARGS.stage:
        av = pd.read_csv(OUT / "annual_values.csv")
        rows = []
        for name, g in av.groupby("name"):
            row = {"name": name}
            for col in ("temp_mean", "rain_total"):
                s = g.set_index("year")[col]
                ok = s.notna()
                y, yrs = s[ok].to_numpy(float), s.index[ok].to_numpy(float)
                row[f"{col}_n_years"] = int(ok.sum())
                if ok.sum() < 40:  # Module 4 MIN_TREND_OBSERVATIONS
                    continue
                gls = sprism.ar1_gls_trend_test(y, yrs)
                diag = sprism.analyze_trends(y, time=yrs, require_regular_spacing=False)
                row[f"{col}_sen_per_decade"] = float(diag.estimates.loc["sen_slope_original", "estimate"]) * 10
                row[f"{col}_gls_p"] = float(gls["p_value"])
                if ok.sum() == 45:
                    d45 = sprism.analyze_trends(y, time=yrs, require_regular_spacing=True)
                    row[f"{col}_mmk_p"] = float(d45.tests.loc["Modified Mann-Kendall (Hamed-Rao)", "p_value"])
                    row[f"{col}_tfpw_p"] = float(d45.tests.loc["Trend-free pre-whitening MK (TFPW-MK)", "p_value"])
            rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / "annual_trends.csv", index=False)
        print("trends done", flush=True)

    if "spatial" in ARGS.stage:
        av = pd.read_csv(OUT / "annual_values.csv")
        meta = pd.read_csv(ARGS.locations).rename(columns={"long": "lon"}).set_index("name")
        thr = spatial.null_threshold(45)
        rows, curves = [], []
        for col, label in (("temp_mean", "Temperature"), ("rain_total", "Precipitation")):
            piv = av.pivot(index="name", columns="year", values=col).dropna(how="any")
            piv = piv.loc[piv.index.intersection(meta.index[meta["elevation"].notna()])]
            m = meta.loc[piv.index]
            zone = np.where(m["elevation"] < 300, "Coastal Plains (<300m)",
                            np.where(m["elevation"] <= 1200, "Deccan Plateau (300-1200m)", "Extreme Mountains (>1200m)"))
            resid = spatial.detrend(piv)
            for zname, mask, maxp in [("All India", np.ones(len(m), bool), 20_000)] + \
                    [(z, zone == z, 8_000) for z in ("Coastal Plains (<300m)", "Deccan Plateau (300-1200m)", "Extreme Mountains (>1200m)")]:
                if mask.sum() < 10:
                    continue
                pairs = spatial.pairwise_dcor_vs_distance(resid.loc[mask], m["lat"].to_numpy()[mask], m["lon"].to_numpy()[mask],
                                                          max_pairs=maxp, seed=42)
                curve = spatial.correlogram(pairs)
                rows.append({"variable": label, "zone": zname, "n_sites": int(mask.sum()), "threshold": thr,
                             "critical_radius_km": spatial.critical_radius(curve, thr)})
                curves.append(curve.assign(variable=label, zone=zname))
        pd.DataFrame(rows).to_csv(OUT / "spatial_radius.csv", index=False)
        pd.concat(curves).to_csv(OUT / "spatial_correlogram.csv", index=False)
        print("spatial done", flush=True)

    if "features" in ARGS.stage:
        sample = maximin_sample(names, 300)
        with pool() as p:
            scores = p.map(features_one, sample, chunksize=4)
        sprism.rank_feature_spaces([s for s in scores if s is not None], 300).to_csv(OUT / "feature_ranking.csv", index=False)
        print("features done", flush=True)

    if "synthetic" in ARGS.stage:
        tasks = [(1000 * ci + s, case, n_seg, n_vars) for ci, case in enumerate(SYN_CASES)
                 for s, (n_seg, n_vars) in enumerate([(n, v) for n in (3, 4, 5, 6) for v in (2, 3)] * 5)]
        with pool() as p:
            pd.DataFrame(p.map(synthetic_one, tasks, chunksize=4)).to_csv(OUT / "synthetic_recovery.csv", index=False)
        print("synthetic done", flush=True)

    if "cycle_synthetic" in ARGS.stage:
        tasks = [(50_000 + 1000 * ci + s, case, n_seg, n_vars) for ci, case in enumerate(CYCLE_CASES)
                 for s, (n_seg, n_vars) in enumerate([(n, v) for n in (3, 4, 5, 6) for v in (2, 3)] * 5)]
        with pool() as p:
            pd.DataFrame(p.map(cycle_synthetic_one, tasks, chunksize=2)).to_csv(OUT / "synthetic_cycle_recovery.csv", index=False)
        print("cycle_synthetic done", flush=True)

    if "robust" in ARGS.stage:
        sample = maximin_sample(names, 100, seed_index=len(names) // 2)
        with pool() as p:
            res = p.map(robust_one, sample, chunksize=2)
        pd.DataFrame([r for rr in res for r in rr]).to_csv(OUT / "robustness.csv", index=False)
        print("robust done", flush=True)

    if "mohali" in ARGS.stage and Path(ARGS.mohali).exists():
        summary, stripes = run_mohali(ARGS.mohali)
        summary.to_csv(OUT / "mohali_spaces.csv", index=False)
        stripes.to_csv(OUT / "mohali_stripes.csv", index=False)
        print("mohali done", flush=True)

    if "cycles" in ARGS.stage and Path(ARGS.mohali).exists():
        routing, seasons, prof, bounds = run_cycles(ARGS.mohali, ARGS.sunspot)
        routing.to_csv(OUT / "cycle_routing.csv", index=False)
        seasons.to_csv(OUT / "cycle_daily_seasons.csv", index=False)
        prof.to_csv(OUT / "cycle_daily_profile.csv", index=False)
        bounds.to_csv(OUT / "cycle_daily_boundaries.csv", index=False)
        print("cycles done", flush=True)

    if "annual" in ARGS.stage:
        t = time.perf_counter()
        with pool() as p:
            res = p.map(annual_one, names, chunksize=2)
        ann = pd.DataFrame([r for rr in res for r in rr])
        ann.to_csv(OUT / "annual_events.csv", index=False)
        rows = []
        for name, g in ann.groupby("name"):
            row = {"name": name}
            for e in EVENTS:
                if e in g:
                    for key, v in boundary_trend(g[e].to_numpy(float), g["year"].to_numpy(float)).items():
                        row[f"{e}_{key}"] = v
            rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / "boundary_trends.csv", index=False)
        print(f"annual: {time.perf_counter() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
