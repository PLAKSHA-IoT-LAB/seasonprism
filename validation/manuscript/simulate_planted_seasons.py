"""Planted-season simulation for the seasonprism manuscript: how the data are made, how the
seasons are planted, how the package is run blind and how it is scored.

    pip install seasonprism             # or: pip install seasonprism-0.2.0-py3-none-any.whl
    python simulate_planted_seasons.py  # both experiments; a few minutes on 8 cores

Writes synthetic_recovery.csv (calendar year, 9 scenarios x 40 places) and
synthetic_cycle_recovery.csv (other cycles, 7 scenarios x 40 places), then prints Tables 1-3.
The functions are copied verbatim from validation/run_validation.py (stages ``synthetic`` and
``cycle_synthetic``), so the numbers are the same as in the report.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one BLAS thread per worker
from multiprocessing import Pool

import numpy as np
import pandas as pd

import seasonprism as sprism
from seasonprism.seasons import circular_smooth


# ------------------------------------------------------------------ scoring helpers
def circ_dist(a, b):
    return np.abs((np.asarray(a, float) - np.asarray(b, float) + 182.5) % 365.0 - 182.5)


def segment_starts(fit):
    """Circular boundary DOYs (start of each chronological segment)."""
    if fit.get("k") is None:
        return np.array([])
    segs = fit["segments"]
    starts = [s["start_doy"] for s in segs]
    if len(segs) > 1 and segs[0]["cluster_id"] == segs[-1]["cluster_id"]:
        starts = starts[1:]  # first and last linear runs are one circular segment
    return np.asarray(starts, dtype=float)


# ------------------------------------------------------------------ 1. calendar year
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


# ------------------------------------------------------------------ 2. other cycles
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


# ------------------------------------------------------------------ run and summarise
SEASONS_X_VARS = [(n, v) for n in (3, 4, 5, 6) for v in (2, 3)] * 5  # 40 places per scenario


def summary(d, err_col="median_abs_boundary_error_days", within="boundaries_within_7d_pct"):
    d = d.assign(exact=d.found_seasons == d.true_seasons)
    return d.groupby("case", sort=False).agg(exact_of_40=("exact", "sum"),
                                             median_error_days=(err_col, "median"),
                                             boundaries_found_pct=(within, "mean")).round(3)


if __name__ == "__main__":
    yearly = [(1000 * ci + s, case, n, v) for ci, case in enumerate(SYN_CASES) for s, (n, v) in enumerate(SEASONS_X_VARS)]
    cycles = [(50_000 + 1000 * ci + s, case, n, v) for ci, case in enumerate(CYCLE_CASES) for s, (n, v) in enumerate(SEASONS_X_VARS)]
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as p:
        y = pd.DataFrame(p.map(synthetic_one, yearly, chunksize=4))
        c = pd.DataFrame(p.map(cycle_synthetic_one, cycles, chunksize=2))
    y.to_csv("synthetic_recovery.csv", index=False)
    c.to_csv("synthetic_cycle_recovery.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 10)
    print("Table 1  calendar year\n", summary(y))
    no_short = y[y.case != "one season only 15-25 days long"]
    print("\nTable 2  planted (rows) vs found (columns), calendar year without the short-season scenario\n",
          pd.crosstab(no_short.true_seasons, no_short.found_seasons))
    print("\nTable 3  other cycles\n", summary(c, within="boundaries_within_tol_pct"))
