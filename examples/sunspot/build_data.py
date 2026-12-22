"""Raw downloads -> data/daily.csv and data/monthly.csv.

Sources (data/raw/):
  SN_d_tot_V2.0.csv, SN_m_tot_V2.0.csv  WDC-SILSO total sunspot number v2 (daily from 1818, monthly from 1749)
  omni2_all_years.dat                    NASA OMNI2 hourly, 1963 onward; columns per omni2_format.txt

Column names avoid the substrings id / index / time / date, because the Living Lab scripts
(06 and 08) silently drop columns whose names contain them.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).parent / "data" / "raw"
OUT = Path(__file__).parent / "data"

# OMNI2 word number (1-based, omni2_format.txt) -> (our name, fill value)
OMNI = {
    9: ("imf_b", 999.9), 17: ("imf_bz", 999.9), 23: ("sw_temp", 9999999.0), 24: ("sw_dens", 999.9),
    25: ("sw_speed", 9999.0), 29: ("sw_press", 99.99), 36: ("e_field", 999.99), 39: ("kp", 99),
    41: ("dst", 99999), 42: ("ae", 9999), 50: ("ap", 999), 51: ("f107", 999.9),
}
MIN_FRACTION = 0.5   # a day needs >= 12 valid hours, a month >= half its days


def silso(path, cols):
    d = pd.read_csv(path, sep=";", header=None, names=cols)
    d["ssn"] = d["ssn"].where(d["ssn"] >= 0)          # -1 = missing
    return d


def omni_daily():
    raw = pd.read_csv(RAW / "omni2_all_years.dat", sep=r"\s+", header=None, usecols=[0, 1, 2, *[w - 1 for w in OMNI]])
    stamp = pd.to_datetime(raw[0].astype(str), format="%Y") + pd.to_timedelta(raw[1] - 1, unit="D")
    out = pd.DataFrame({"day": stamp})
    for word, (name, fill) in OMNI.items():
        v = raw[word - 1].astype(float)
        out[name] = v.where(~np.isclose(v, fill))
    out["kp"] = out["kp"] / 10.0                          # stored as Kp*10
    g = out.groupby("day")
    daily = g.mean()
    daily = daily.where(g.count() >= 24 * MIN_FRACTION)  # too few valid hours -> missing
    return daily


def main():
    sd = silso(RAW / "SN_d_tot_V2.0.csv", ["y", "m", "d", "decyear", "ssn", "sd", "nobs", "definitive"])
    sd.index = pd.to_datetime(dict(year=sd.y, month=sd.m, day=sd.d))
    daily = sd[["ssn"]].join(omni_daily(), how="left")
    daily.index.name = "day"
    daily.to_csv(OUT / "daily.csv", float_format="%.4g")

    # Monthly: SILSO's own monthly mean for ssn; OMNI monthly mean of valid days.
    sm = silso(RAW / "SN_m_tot_V2.0.csv", ["y", "m", "decyear", "ssn", "sd", "nobs", "definitive"])
    sm.index = pd.to_datetime(dict(year=sm.y, month=sm.m, day=1))
    om = daily.drop(columns="ssn").resample("MS")
    monthly = sm[["ssn"]].join(om.mean().where(om.count() >= om.size().to_frame().values * MIN_FRACTION), how="left")
    monthly.index.name = "month"
    monthly.to_csv(OUT / "monthly.csv", float_format="%.4g")

    for name, t in (("daily", daily), ("monthly", monthly)):
        cov = t.notna().mean().round(2)
        first = {c: str(t[c].first_valid_index())[:10] for c in t}
        print(f"{name}: {len(t)} rows {t.index[0].date()}..{t.index[-1].date()}")
        print(pd.DataFrame({"first": first, "coverage": cov}).to_string())


if __name__ == "__main__":
    main()
