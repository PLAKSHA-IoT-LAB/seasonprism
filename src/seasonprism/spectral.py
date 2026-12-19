"""Annual / semi-annual harmonic strength and timing from a daily series (manuscript Module 0)."""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["fill_daily", "amplitude_phase"]

BANDS = {"182": (170.0, 195.0), "365": (350.0, 380.0)}


def fill_daily(daily: pd.Series) -> pd.Series:
    """Put a date-indexed series on a gap-free daily grid (FFT needs equal spacing).

    Internal gaps are time-interpolated; edge gaps take the nearest observed day.
    """
    daily = pd.to_numeric(daily, errors="coerce").copy()
    daily.index = pd.to_datetime(daily.index).normalize()
    daily = daily.groupby(level=0).mean().sort_index()
    if daily.empty:
        return daily
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"))
    return daily.interpolate(method="time", limit_area="inside").ffill().bfill().astype(float)


def amplitude_phase(daily: pd.Series, bands=BANDS, prefix="") -> dict:
    """Strongest FFT peak inside each period band: ``{prefix}amplitude_<band>``, ``{prefix}phase_<band>``.

    Needs >= 400 finite, evenly spaced days (use ``fill_daily``). Phase is in radians.
    """
    if daily.empty or daily.notna().sum() < 400:
        return {}
    y = daily.to_numpy(dtype=float)
    if not np.isfinite(y).all():
        return {}
    y = y - np.mean(y)
    spectrum = np.fft.rfft(y)
    freq = np.fft.rfftfreq(len(y), d=1.0)
    periods = np.full(freq.shape, np.inf)
    periods[freq > 0] = 1.0 / freq[freq > 0]
    amps = (2.0 / len(y)) * np.abs(spectrum)
    phases = np.angle(spectrum)
    out = {}
    for label, (lo, hi) in bands.items():
        ok = (periods >= lo) & (periods <= hi)
        if ok.any():
            sel = int(np.flatnonzero(ok)[np.argmax(amps[ok])])
            out[f"{prefix}amplitude_{label}"] = float(amps[sel])
            out[f"{prefix}phase_{label}"] = float(phases[sel])
    return out
