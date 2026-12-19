"""Seasons inside any cycle, not only the calendar year.

The validated core (``climatology`` / ``discover``) works on 365 slots in a ``DOY365`` column.
For the calendar year a slot is a day of year. For any other cycle -- found by FFT or given in
days, longer or shorter than a year -- each timestamp gets its position inside its own cycle
(0 at one boundary, 1 at the next), spread over the same 365 slots. Nothing in the core changes.

    out, info = prepare_cycle(daily, signal="ssn")               # FFT period, auto boundaries
    out, info = prepare_cycle(daily, signal="x", period_days=29.5)   # user's cut-off
    prof, _ = climatology(out, features, min_valid_doys=info["min_valid_doys"])
    fit = discover(prof, features)
    summary, dates = season_times(fit, info["boundaries"])       # seasons in years/months/days
    ticks = cycle_ticks(info["boundaries"])                      # real-time axis for plots

A dominant period of about a year (``annual`` days) keeps the plain calendar route.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from .seasons import to_365_doy

__all__ = ["dominant_period", "find_boundaries", "fixed_boundaries", "to_cycle_doy365",
           "prepare_cycle", "season_times", "cycle_ticks"]

SLOTS = 365
_UNITS = [("yr", 365.25, 730.0), ("mo", 365.25 / 12, 60.0), ("d", 1.0, 2.0), ("h", 1 / 24, 0.0)]


def _step_days(index):
    """Mean spacing in days; the mean (not median) keeps monthly data at 30.44 d."""
    idx = pd.DatetimeIndex(index)
    span = (idx[-1].to_pydatetime() - idx[0].to_pydatetime()).total_seconds() / 86400  # > 292 yr overflows Timedelta
    return span / (len(idx) - 1)


def _days(times, origin):
    """Days from ``origin`` as floats; integer nanoseconds, so records longer than 292 years work."""
    return (pd.DatetimeIndex(times).as_unit("ns").asi8 - pd.Timestamp(origin).as_unit("ns").value) / 8.64e13


def _clean(series):
    y = pd.Series(series).interpolate().bfill().ffill().to_numpy(float)
    return y - y.mean()


def _refine_period(series, period_days, harmonics=4):
    """Peak of the continuous spectrum next to an FFT line, summed over its first harmonics.

    FFT periods are quantised to record/k (7.011 d for a 7 d cycle over 3 years); a fixed cut
    drifts by that error every cycle, so a regular cycle is cut at the refined period.
    """
    y = _clean(series)
    step = _step_days(series.index)
    t = np.arange(len(y))
    f0, df = step / period_days, 1 / len(y)
    fs = np.linspace(f0 - df, f0 + df, 201)
    power = [sum(abs(np.dot(np.exp(-2j * np.pi * h * f * t), y)) for h in range(1, harmonics + 1)) for f in fs]
    return float(step / fs[int(np.argmax(power))])


def dominant_period(series, floor_ratio=3.0, window=31):
    """FFT of an evenly spaced, date-indexed series -> ``(period_days, peak/floor, spectrum)``.

    The period is the highest-amplitude peak among those at least ``floor_ratio`` x a
    running-median noise floor, between 2 rows and a third of the record (3+ repeats).
    Ranking by the ratio alone would favour long lines seen only a few times.
    """
    step = _step_days(series.index)
    y = _clean(series)
    amp = np.abs(np.fft.rfft(y)) / len(y)
    freq = np.fft.rfftfreq(len(y), d=1.0)
    floor = median_filter(amp, size=window, mode="nearest")
    period = np.full_like(freq, np.inf)
    period[1:] = 1 / freq[1:]
    ok = (period >= 2) & (period <= len(y) / 3)
    peaks, _ = find_peaks(amp)
    peaks = peaks[ok[peaks]]
    clear = peaks[amp[peaks] >= floor_ratio * floor[peaks]]
    if clear.size == 0:
        raise ValueError(f"no spectral line stands {floor_ratio}x above the noise floor; "
                         "pass period_days yourself")
    best = clear[np.argmax(amp[clear])]
    # A cycle with several seasons can carry more power in a harmonic (P/2, P/3) than in P itself.
    # Prefer the fundamental: a clear line at a whole multiple of the strongest one's period, with at
    # least 20% of its amplitude (weaker lines there are more likely noise); the strongest such line.
    under = [c for m in range(2, 5) for c in clear[np.abs(clear - best / m) <= 1] if amp[c] >= 0.2 * amp[best]]
    if under:
        best = max(under, key=lambda c: amp[c])
    spectrum = pd.DataFrame({"period_days": period * step, "amplitude": amp, "noise_floor": floor})
    return float(period[best] * step), float(amp[best] / floor[best]), spectrum


def find_boundaries(series, period_days, kind="min", spacing=0.75):
    """Cycle boundaries: minima (or maxima) of the smoothed series, at least ``spacing`` x period apart.

    Smoothing is a tapered running mean about period/10 long (13 months for the 11-yr solar
    cycle, i.e. SILSO's own smoothing); short windows (< 3 rows) mean no smoothing.
    Returns ``(boundaries, smoothed)``.
    """
    s = pd.Series(series).interpolate()
    rows = period_days / _step_days(s.index)
    n = int(round(rows / 10))
    n += (n % 2 == 0)
    if n >= 3:
        w = np.r_[0.5, np.ones(n - 2), 0.5] / (n - 1)
        h = n // 2
        s = pd.Series(np.convolve(s.to_numpy(float), w, mode="same"), index=s.index).iloc[h:-h]
    sign = -1 if kind == "min" else 1
    idx, _ = find_peaks(sign * s.to_numpy(float), distance=max(1, int(spacing * rows)))
    return s.index[idx], s


def fixed_boundaries(start, period_days, end):
    """Boundaries every ``period_days`` from ``start``: right for strictly regular cycles
    (day, tide, lunar month). On irregular cycles the fold drifts -- for sunspots, steps of
    133.4 months from 1964 put the 1996 minimum 21 months off -- so use ``find_boundaries``."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    n = int((end - start) / pd.Timedelta(days=period_days)) + 1
    return pd.DatetimeIndex([start + k * pd.Timedelta(days=period_days) for k in range(n + 1)])


def to_cycle_doy365(times, boundaries):
    """``(cycle, DOY365)`` for each timestamp: cycle number and position in it on slots 1..365.

    A timestamp in [b_i, b_i+1) gets cycle i and slot 1 + floor(365 x fraction). Timestamps
    outside complete cycles get NaN (an unfinished cycle has no known length).
    """
    t = pd.DatetimeIndex(times)
    b = pd.DatetimeIndex(boundaries).sort_values()
    i = b.searchsorted(t, side="right") - 1
    ok = (i >= 0) & (i < len(b) - 1)
    cycle = np.full(len(t), np.nan)
    doy = np.full(len(t), np.nan)
    j = i[ok]
    frac = np.asarray((t[ok] - b[j]) / (b[j + 1] - b[j]), dtype=float)
    cycle[ok] = j
    doy[ok] = np.minimum(1 + np.floor(frac * SLOTS), SLOTS)
    return cycle, doy


def prepare_cycle(df, signal, period_days=None, boundaries=None, time_col=None,
                  kind="min", fixed=False, annual=(330.0, 400.0)):
    """Add ``cycle`` and ``DOY365`` to ``df`` for its dominant cycle. Returns ``(df, info)``.

    signal       column of ``df`` or a date-indexed series (any even spacing) used to find the
                 period and boundaries, e.g. a monthly series while ``df`` is daily.
    period_days  the user's cut-off; ``None`` = FFT (``dominant_period``).
    boundaries   the user's own boundaries (e.g. official minima); skips detection.
    fixed        cut every ``period_days``, anchored at the typical detected boundary: best for
                 strictly regular cycles (day, tide). Detected boundaries fall on whole time steps,
                 so with few samples per cycle they scatter samples unevenly across the slots.
    A period inside ``annual`` (and no boundaries given) keeps the calendar day of year.

    ``info``: route, period_days, peak_ratio, boundaries, min_valid_doys (pass it to
    ``climatology``: a cycle sampled fewer than 365 times per cycle fills fewer slots).
    """
    d = df.copy()
    times = pd.DatetimeIndex(d[time_col] if time_col else d.index)
    sig = d[signal] if isinstance(signal, str) else signal
    if time_col and isinstance(signal, str):
        sig = pd.Series(sig.to_numpy(), index=times)
    info = {"period_days": period_days, "peak_ratio": None}
    if boundaries is None:
        if period_days is None:
            info["period_days"], info["peak_ratio"], _ = dominant_period(sig)
        if annual[0] <= info["period_days"] <= annual[1]:
            d["DOY365"] = to_365_doy(times).to_numpy()
            d["cycle"] = times.year
            info.update(route="calendar", boundaries=None, min_valid_doys=300)
            return d, info
        boundaries, _ = find_boundaries(sig, info["period_days"], kind=kind)
        if fixed:   # anchor at the typical boundary (circular mean of the detected ones), then cut every period
            P = info["period_days"]
            if period_days is None:
                P = info["period_days"] = _refine_period(sig, P)
            ang = 2 * np.pi * (_days(boundaries, boundaries[0]) % P) / P
            off = np.angle(np.exp(1j * ang).mean()) % (2 * np.pi) / (2 * np.pi) * P
            start = boundaries[0] + pd.Timedelta(days=off)
            boundaries = fixed_boundaries(start - pd.Timedelta(days=P) * int(_days([start], times.min())[0] / P),
                                          P, times.max())
    boundaries = pd.DatetimeIndex(boundaries).sort_values()
    if len(boundaries) < 2:
        raise ValueError("need at least two boundaries (one complete cycle)")
    if info["period_days"] is None:
        info["period_days"] = float(np.diff(boundaries).mean() / pd.Timedelta(days=1))
    d["cycle"], d["DOY365"] = to_cycle_doy365(times, boundaries)
    per_cycle = d["cycle"].value_counts().median() if d["cycle"].notna().any() else 0
    info.update(route="cycle", boundaries=boundaries,
                min_valid_doys=int(round(300 / SLOTS * min(SLOTS, per_cycle))))
    return d, info


def _unit(mean_days):
    return next((u, size) for u, size, at_least in _UNITS if mean_days >= at_least)


def season_times(fit, boundaries):
    """Seasons from ``discover`` in real time. Returns ``(summary, dates)``.

    summary: one row per season -- slots, fraction of the cycle, and start/end in years,
             months, days or hours since the boundary (at the mean cycle length).
    dates:   one row per season per complete cycle, with real start/end timestamps.
    """
    b = pd.DatetimeIndex(boundaries).sort_values()
    lengths = np.diff(b) / pd.Timedelta(days=1)
    unit, size = _unit(lengths.mean())
    summary, dates = [], []
    for n, s in enumerate(fit.get("segments", [])):
        f0, f1 = (s["start_doy"] - 1) / SLOTS, s["end_doy"] / SLOTS
        summary.append({"season": n, "cluster": s["cluster_id"], "start_slot": s["start_doy"],
                        "end_slot": s["end_doy"], "start_frac": round(f0, 3), "end_frac": round(f1, 3),
                        f"start_{unit}": round(f0 * lengths.mean() / size, 2),
                        f"end_{unit}": round(f1 * lengths.mean() / size, 2)})
        for i in range(len(b) - 1):
            j = i if f1 > f0 else i + 1          # a season crossing the boundary ends in the next cycle
            end = b[j] + f1 * (b[j + 1] - b[j]) if j + 1 < len(b) else pd.NaT
            dates.append({"cycle": i, "season": n, "cluster": s["cluster_id"],
                          "start": b[i] + f0 * (b[i + 1] - b[i]), "end": end})
    return pd.DataFrame(summary), pd.DataFrame(dates)


def cycle_ticks(boundaries, max_ticks=8):
    """Real-time ticks for an axis drawn on slots: ``DataFrame(slot, frac, label)``.

    Unit follows the mean cycle length: years (>= 2 yr), months (>= 60 d), days (>= 2 d),
    else hours. Plain data, so any plotting library can use it.
    """
    b = pd.DatetimeIndex(boundaries).sort_values()
    mean_days = float(np.diff(b).mean() / pd.Timedelta(days=1))
    unit, size = _unit(mean_days)
    total = mean_days / size
    step = next(st for st in (0.25, 0.5, 1, 2, 3, 4, 6, 12, 24, 50, 100) if total / st < max_ticks)
    vals = np.arange(0, total + 1e-9, step)
    frac = vals / total
    return pd.DataFrame({"slot": 1 + frac * SLOTS, "frac": frac,
                         "label": [f"{v:g} {unit}" for v in vals]})
