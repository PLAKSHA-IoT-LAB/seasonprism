"""Any-cycle route: synthetic cycles with known answers, plus the sunspot case if its data is present."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import seasonprism as sprism

RNG = np.random.default_rng(0)
SUNSPOT = Path(__file__).resolve().parents[1] / "validation" / "sunspot"


def _irregular(lengths_days, freq, noise=0.05):
    """Cosine cycles of the given lengths, minimum at each boundary; returns (series, true boundaries)."""
    b = pd.Timestamp("1900-01-01") + pd.to_timedelta(np.r_[0, np.cumsum(lengths_days)], unit="D")
    t = pd.date_range(b[0], b[-1], freq=freq)
    cyc, doy = sprism.to_cycle_doy365(t, b)
    y = 1 - np.cos(2 * np.pi * (doy - 1) / 365) + noise * RNG.standard_normal(len(t))
    return pd.Series(y, index=t)[~np.isnan(cyc)], b


def test_fft_finds_known_long_period():
    s, _ = _irregular([7 * 365.25] * 14, "MS")
    period, ratio, _ = sprism.dominant_period(s)
    assert abs(period / 365.25 - 7) < 0.25 and ratio >= 3


def test_boundaries_follow_irregular_cycles():
    lengths = np.array([9, 12, 10.5, 13, 9.5, 11, 12.5, 10, 11.5, 10]) * 365.25
    s, truth = _irregular(lengths, "MS")
    period, _, _ = sprism.dominant_period(s)
    found, _ = sprism.find_boundaries(s, period)
    inner = truth[1:-1]
    err = [min(abs((f - t).days) for f in found) for t in inner]
    assert max(err) < 75          # within ~2.5 months of every true minimum
    # A fixed fold drifts on the same data.
    fixed = sprism.fixed_boundaries(found[0], period, s.index[-1])
    drift = [min(abs((f - t).days) for f in fixed) for t in inner]
    assert max(drift) > 300


def test_to_cycle_doy365_slots_and_edges():
    b = pd.to_datetime(["2000-01-01", "2000-01-11", "2000-01-21"])
    t = pd.to_datetime(["1999-12-31", "2000-01-01", "2000-01-06", "2000-01-11", "2000-01-20", "2000-01-21"])
    cyc, doy = sprism.to_cycle_doy365(t, b)
    assert np.isnan(cyc[0]) and np.isnan(cyc[-1])          # outside complete cycles
    assert list(cyc[1:5]) == [0, 0, 1, 1]
    assert list(doy[1:5]) == [1, 183, 1, 329]


@pytest.mark.parametrize("period, freq, unit", [(29.53, "D", "d"), (182.6, "D", "mo"), (1.0, "h", "h")])
def test_short_cycles_fold_and_discover(period, freq, unit):
    n = int(60 * period / pd.Timedelta(1, freq).total_seconds() * 86400)
    t = pd.date_range("2000-01-01", periods=n, freq=freq)
    phase = (t - t[0]) / pd.Timedelta(days=period)
    df = pd.DataFrame({"x": np.sin(2 * np.pi * phase) + 0.1 * RNG.standard_normal(n),
                       "y": np.cos(2 * np.pi * phase) + 0.1 * RNG.standard_normal(n)}, index=t)
    out, info = sprism.prepare_cycle(df, "x")
    assert info["route"] == "cycle" and abs(info["period_days"] / period - 1) < 0.03
    prof, _ = sprism.climatology(out, ["x", "y"], min_valid_doys=info["min_valid_doys"])
    fit = sprism.discover(prof, ["x", "y"])
    assert fit["status"] == "ok" and fit["k"] >= 2
    assert cycle_unit(info["boundaries"]) == unit


def cycle_unit(b):
    return sprism.cycle_ticks(b)["label"].iloc[-1].split()[-1]


def test_annual_period_keeps_calendar_route():
    t = pd.date_range("1990-01-01", "2019-12-31", freq="D")
    df = pd.DataFrame({"x": np.sin(2 * np.pi * t.day_of_year / 365.25)}, index=t)
    out, info = sprism.prepare_cycle(df, "x")
    assert info["route"] == "calendar"
    assert (out["DOY365"].dropna() == sprism.to_365_doy(t).dropna().to_numpy()).all()


def test_user_period_and_boundaries():
    s, truth = _irregular([11 * 365.25] * 8, "MS")
    df = s.to_frame("x")
    _, info = sprism.prepare_cycle(df, "x", period_days=11 * 365.25)
    assert info["peak_ratio"] is None and info["route"] == "cycle"
    out, info = sprism.prepare_cycle(df, "x", boundaries=truth)
    assert (info["boundaries"] == truth).all() and abs(info["period_days"] / 365.25 - 11) < 0.01


def test_ticks_and_season_times():
    b = pd.date_range("1900-01-01", periods=5, freq=pd.Timedelta(days=11.1 * 365.25))
    ticks = sprism.cycle_ticks(b)
    assert list(ticks["label"]) == ["0 yr", "2 yr", "4 yr", "6 yr", "8 yr", "10 yr"]
    assert ticks["slot"].iloc[0] == 1 and ticks["frac"].iloc[-1] < 1
    fit = {"segments": [{"start_doy": 1, "end_doy": 150, "cluster_id": 0},
                        {"start_doy": 151, "end_doy": 300, "cluster_id": 1},
                        {"start_doy": 301, "end_doy": 365, "cluster_id": 0}]}
    summary, dates = sprism.season_times(fit, b)
    assert list(summary.columns[-2:]) == ["start_yr", "end_yr"]
    assert summary["end_yr"].iloc[-1] == 11.1
    assert len(dates) == 3 * 4 and (dates["end"] > dates["start"]).all()
    # A season that crosses the boundary ends in the next cycle (none after the last one).
    wrap = {"segments": [{"start_doy": 300, "end_doy": 50, "cluster_id": 0}]}
    _, d = sprism.season_times(wrap, b)
    assert (d["end"].iloc[:-1] > b[1:-1]).all() and pd.isna(d["end"].iloc[-1])


@pytest.mark.skipif(not (SUNSPOT / "results" / "minima.csv").is_file(), reason="sunspot data not present")
def test_sunspot_matches_reported_results():
    monthly = pd.read_csv(SUNSPOT / "data/monthly.csv", index_col=0, parse_dates=True)
    period, _, _ = sprism.dominant_period(monthly["ssn"])
    assert round(period / (365.25 / 12), 1) == 133.4
    found, _ = sprism.find_boundaries(monthly["ssn"], period)
    reported = pd.to_datetime(pd.read_csv(SUNSPOT / "results/minima.csv")["minimum"])
    assert list(found) == list(reported)


def test_fixed_fold_anchors_at_typical_boundary():
    t = pd.date_range("2000-01-01", periods=24 * 400, freq="h")
    hour = t.hour + t.minute / 60
    temp = -np.cos(2 * np.pi * (hour - 5) / 24) + 0.3 * RNG.standard_normal(len(t))   # coldest at 05:00
    df = pd.DataFrame({"temp": temp, "rh": -temp + 0.3 * RNG.standard_normal(len(t))}, index=t)
    out, info = sprism.prepare_cycle(df, "temp", period_days=1.0, fixed=True)
    b = info["boundaries"]
    assert b.hour.nunique() == 1 and abs(b.hour[0] - 5) <= 1          # every cut at the same, typical hour
    assert out["DOY365"].nunique() == 24                               # one slot per hour: no scatter
    prof, _ = sprism.climatology(out, ["temp", "rh"], min_valid_doys=info["min_valid_doys"])
    assert sprism.discover(prof, ["temp", "rh"])["status"] == "ok"


def test_fft_prefers_fundamental_and_refines_period():
    """Found by the planted-season simulation: a weekly cycle whose second harmonic is the strongest
    line must still give 7 d, and the fixed cut must use the refined period, not the FFT bin."""
    t = pd.date_range("2020-01-01", periods=3 * 365 * 24, freq="h")
    ph = 2 * np.pi * (t - t[0]).total_seconds().to_numpy() / 86400 / 7
    y = 0.6 * np.cos(ph) + 1.0 * np.cos(2 * ph + 1) + 0.3 * RNG.standard_normal(len(t))
    s = pd.Series(y, index=t)
    period, _, spec = sprism.dominant_period(s)
    assert abs(period - 7) < 0.1  # not 3.5
    _, info = sprism.prepare_cycle(pd.DataFrame({"y": s}), "y", fixed=True)
    assert abs(info["period_days"] - 7) < 0.002  # FFT bin alone gives 7.011


def test_records_longer_than_292_years():
    t = pd.date_range("1720-01-01", "2029-12-01", freq="MS")  # 310 years: beyond a pandas Timedelta
    s = pd.Series(-np.cos(2 * np.pi * np.arange(len(t)) / 132) + 0.05 * RNG.standard_normal(len(t)), index=t)
    period, _, _ = sprism.dominant_period(s)
    assert abs(period / 365.25 - 11) < 0.5
