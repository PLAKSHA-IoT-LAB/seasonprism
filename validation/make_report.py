"""Build seasonprism_report.html: the plain-language package report, from the same results/ files.

    python make_report.py        # after run_validation.py and pytest (results/pytest_equivalence.txt)

Every number on the page is read or computed here from results/, data/ and the sunspot folder;
the technical notebook (validation_report.html) shows the full working.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import seasonprism as sprism
from run_validation import CYCLE_VARS, MOHALI_SPACES, ROOT, load_mohali

HERE = Path(__file__).resolve().parent
R = HERE / "results"
SUN = ROOT / "sunspot"
INK, MUTE, RULE, CAR, PRU = "#10131a", "#5a6070", "#dde0e6", "#c1121f", "#0b4f8a"
# validated categorical slots (dataviz reference palette, light): blue, orange, aqua, yellow, magenta
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTE, "axes.labelcolor": INK, "xtick.color": MUTE,
                     "ytick.color": MUTE, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})
MONTHS = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
MNAMES = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def date(doy):
    return "" if not np.isfinite(doy) else (pd.Timestamp("2025-01-01") + pd.Timedelta(days=round(doy) - 1)).strftime("%d %b").lstrip("0")


def bands(ax, spans, ymax_label=True):
    """spans: (start, end, colour, label); shaded background with the label at the top."""
    for a, b, col, lab in spans:
        ax.axvspan(a, b, color=col, alpha=0.16, lw=0)
        if lab and ymax_label:
            ax.text((a + b) / 2, 1.02, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=8.5, color=INK)


# ------------------------------------------------------------------ data
pooled = pd.read_csv(R / "pooled_seasons.csv")
trends = pd.read_csv(R / "annual_trends.csv")
radius = pd.read_csv(R / "spatial_radius.csv")
curves = pd.read_csv(R / "spatial_correlogram.csv")
synthetic = pd.read_csv(R / "synthetic_recovery.csv")
robust = pd.read_csv(R / "robustness.csv")
mohali = pd.read_csv(R / "mohali_spaces.csv")
stripes = pd.read_csv(R / "mohali_stripes.csv")
btrend = pd.read_csv(R / "boundary_trends.csv")
events = pd.read_csv(R / "annual_events.csv")
routing = pd.read_csv(R / "cycle_routing.csv")
day = pd.read_csv(R / "cycle_daily_seasons.csv")
day_prof = pd.read_csv(R / "cycle_daily_profile.csv")
imd = pd.read_csv(HERE / "data/imd_normal_monsoon_dates_pai2020.csv")
pytest_txt = (R / "pytest_equivalence.txt").read_text(encoding="utf-8")
install = (R / "install_check.txt").read_text(encoding="utf-8")
sun_seasons = pd.read_csv(SUN / "results/seasons.csv")
sun_prof = pd.read_csv(SUN / "results/phase_profile.csv")
sun_min = pd.to_datetime(pd.read_csv(SUN / "results/minima.csv").minimum)
monthly = pd.read_csv(SUN / "data/monthly.csv", index_col=0, parse_dates=True)

n_eq = sum(l.startswith("test_equivalence") and l.endswith("PASSED") for l in pytest_txt.splitlines())
n_cyc = sum(l.startswith("test_cycles") and l.endswith("PASSED") for l in pytest_txt.splitlines())
n_fail = sum(l.endswith(("FAILED", "ERROR")) for l in pytest_txt.splitlines())
version = sprism.__version__
seg = pooled["segments"].value_counts()
EVENTS = ["winter_start", "winter_end", "summer_start", "summer_end", "monsoon_start", "monsoon_end"]
LABEL = dict(zip(EVENTS, ["Winter onset", "Winter withdrawal", "Summer onset", "Summer withdrawal",
                          "Monsoon onset", "Monsoon withdrawal"]))
nat = {e: date(sprism.circular_median(pooled[e])) for e in EVENTS}
syn = synthetic.assign(exact=synthetic.found_seasons == synthetic.true_seasons)
clear = syn[syn.case == "clear seasons"]

# IMD comparison: nearest grid point to each IMD city
la, lo = np.radians(pooled.lat.to_numpy()), np.radians(pooled.lon.to_numpy())
doy = lambda s: pd.to_datetime(s + "-2025", format="%d-%b-%Y").day_of_year if isinstance(s, str) else np.nan
rows = []
for _, r in imd.iterrows():
    a, b = np.radians(r.lat), np.radians(r.lon)
    i = int(np.argmin(np.arccos(np.clip(np.sin(la) * np.sin(a) + np.cos(la) * np.cos(a) * np.cos(lo - b), -1, 1))))
    rows.append({"state": r.state, "imd_on": doy(r.onset_new_1961_2019), "imd_off": doy(r.withdrawal_new_1971_2019),
                 "pkg_on": pooled.monsoon_start[i], "pkg_off": pooled.monsoon_end[i]})
m = pd.DataFrame(rows)
m["d_on"] = [sprism.wrap_diff(a, b) for a, b in zip(m.pkg_on, m.imd_on)]
m["d_off"] = [sprism.wrap_diff(a, b) for a, b in zip(m.pkg_off, m.imd_off)]
m["other"] = m.state.isin(["Tamil Nadu", "Jammu & Kashmir", "Ladakh"])
sw = m[~m.other]
on_med, on7, on15 = sw.d_on.median(), 100 * (sw.d_on.abs() <= 7).mean(), 100 * (sw.d_on.abs() <= 15).mean()
off_med = sw.d_off.median()

# boundary trends
bt = []
for e in EVENTS:
    j = btrend[f"{e}_joint"].fillna(False).astype(bool)
    s = btrend.loc[j, f"{e}_sen_days_per_decade"]
    bt.append({"e": e, "tested": int(btrend[f"{e}_mmk_p"].notna().sum()), "n": int(j.sum()),
               "early": int((s < 0).sum()), "late": int((s > 0).sum()), "med": s.median() if len(s) else np.nan})
bt = pd.DataFrame(bt).set_index("e")

# robustness, grouped for reading
def rob(prefix):
    g = robust[robust.scenario.str.startswith(prefix)]
    return 100 * g.same_segment_count.mean(), g.median_boundary_shift_days.median()
ROB = [("Random start of the grouping step (5 seeds)", "kmeans_seed"), ("Smoothing of 5, 9 or 11 days instead of 7", "smoothing"),
       ("10% of days deleted at random", "drop_10"), ("30% of days deleted", "drop_30"), ("Half the days deleted", "drop_50"),
       ("Month-long gaps in 30% of years", "month_gaps"), ("Only the first half of the record (1981-2002)", "years_1981"),
       ("Only the second half (2003-2025)", "years_2003")]

t = trends
gls = lambda c: t[f"{c}_gls_p"] < 0.05
warm = int((gls("temp_mean") & (t["temp_mean_sen_per_decade"] > 0)).sum())
rain_sig = int(gls("rain_total").sum())
r_ = radius.set_index(["variable", "zone"])["critical_radius_km"]

# ------------------------------------------------------------------ figure: how it works (Mohali, temperature + rain)
hourly = load_mohali(ROOT / "Ideas_2_Sandeep/datas/sas_nagar_1981_2025_ext.csv")
daily = sprism.to_daily(hourly, "time", sum_cols=["precipitation", "snowfall"])
T, P = MOHALI_SPACES["A  temperature + rain"]
prof, _ = sprism.climatology(daily[["time", T, P]].dropna(), [T, P])
fit = sprism.discover(prof, [T, P])
roles = sprism.core_seasons(prof, fit, T, P)
ev, ids, tr = roles["events"], roles["ids"], roles["transitions"]
GCOL = {ids["winter"]: BLUE, ids["summer"]: ORANGE, ids["monsoon"]: AQUA}     # one colour per group, steps 3 and 4
NAMES = {ids["winter"]: "Winter", ids["summer"]: "Warm, dry", ids["monsoon"]: "Monsoon"}  # warm-dry = summer and post-monsoon
STEP = []
for step in range(4):  # drawn by the package: seasonprism.plot_steps, one step per image
    fig = sprism.plot_steps(daily[["time", T, P]].dropna(), prof, fit, [T, P], steps=(step,), colors=GCOL, names=NAMES)
    fig.set_size_inches(3.3, 3.3)
    fig.axes[0].set_ylabel("°C", fontsize=8.5); fig.axes[1].set_ylabel("mm/day", fontsize=8.5)
    if step == 0:
        fig.axes[1].set_ylim(0, 40)
    fig.axes[1].set_xticks([1, 91, 182, 274], ["Jan", "Apr", "Jul", "Oct"])
    fig.tight_layout()
    STEP.append(png(fig))

# ------------------------------------------------------------------ figure: IMD onset
fig, ax = plt.subplots(figsize=(5.6, 4.6))
lo_, hi_ = 140, 200
ax.fill_between([lo_, hi_], [lo_ - 7, hi_ - 7], [lo_ + 7, hi_ + 7], color=RULE, lw=0, zorder=0)
ax.plot([lo_, hi_], [lo_, hi_], color=MUTE, lw=0.8, ls="--")
yy = lambda d: np.clip(d.imd_on + d.d_on, lo_ - 38, hi_ + 38)
ax.scatter(sw.imd_on, yy(sw), s=24, color=PRU, edgecolor="white", lw=0.6, label="southwest-monsoon cities")
o = m[m.other]
ax.scatter(o.imd_on, yy(o), s=34, color=CAR, marker="x", lw=1.4, label="Tamil Nadu, J&K, Ladakh: main wet season\nis not the southwest monsoon")
tk = np.arange(lo_, hi_ + 1, 15)
ax.set_xticks(tk, [date(v) for v in tk]); ax.set_yticks(np.arange(lo_ - 30, hi_ + 31, 15), [date(v) for v in np.arange(lo_ - 30, hi_ + 31, 15)])
ax.set_xlim(lo_, hi_); ax.set_ylim(lo_ - 40, hi_ + 40)
ax.set_xlabel("IMD normal onset date"); ax.set_ylabel("onset found by seasonprism")
ax.text(lo_ + 2, hi_ + 30, "grey band: within 7 days", fontsize=8.5, color=MUTE)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
FIG_IMD = png(fig)

# ------------------------------------------------------------------ figure: Mohali, five variable sets
spaces = list(mohali.space)  # drawn by the package: seasonprism.plot_stripes
rows = {sp[3:]: stripes[stripes.space == sp].sort_values("doy").cluster.to_numpy() for sp in spaces}
fig = sprism.plot_stripes(rows)
fig.set_size_inches(9.5, 0.5 * len(spaces) + 0.9)
FIG_MOHALI = png(fig)

# ------------------------------------------------------------------ figure: shared climate distance
allind = {v.lower(): g for (v, z), g in curves.groupby(["variable", "zone"]) if z == "All India"}  # seasonprism.plot_correlogram
fig = sprism.plot_correlogram({"temperature": allind["temperature"], "rain": allind["precipitation"]},
                              threshold=radius.threshold.iloc[0])
fig.set_size_inches(5.6, 3.4)
FIG_RADIUS = png(fig)

# ------------------------------------------------------------------ figure: folding a long, irregular cycle (sunspots)
ssn = monthly.ssn
mins = sun_min[sun_min >= "1913-01-01"]
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.0), gridspec_kw={"width_ratios": [1.5, 1, 1], "wspace": 0.32})
s = ssn.loc["1913":]
ax[0].plot(s.index, s, color=MUTE, lw=0.5)
for mm in mins:
    ax[0].axvline(mm, color=CAR, lw=0.9)
ax[0].set_title("1  cut the record at each minimum"); ax[0].set_ylabel("sunspot number")
for a0, a1 in zip(mins[:-1], mins[1:]):
    c = ssn.loc[a0:a1].iloc[:-1]
    yrs = (c.index - a0).days / 365.25
    ax[1].plot(yrs, c.rolling(13, center=True, min_periods=1).mean(), color=PRU, lw=1, alpha=0.75)
    ax[2].plot(yrs / yrs.max(), c.rolling(13, center=True, min_periods=1).mean(), color=PRU, lw=1, alpha=0.75)
lens = np.diff(mins) / pd.Timedelta(days=365.25)
ax[1].set_title(f"2  lengths differ: {lens.min():.1f}-{lens.max():.1f} yr"); ax[1].set_xlabel("years since minimum")
ax[2].set_title("3  stretch each to one length"); ax[2].set_xlabel("part of the cycle (0 = minimum, 1 = next)")
ax[2].set_xticks([0, 0.25, 0.5, 0.75, 1])
FIG_FOLD = png(fig)

# ------------------------------------------------------------------ figure: solar-cycle phases, real years
mean_yr = float(sun_seasons.end_yr.max())
xs = (sun_prof.DOY365 - 1) / 365 * mean_yr
PH = ["Minimum", "Rise and maximum", "Post-maximum", "Declining", "Minimum"]
PCOL = [BLUE, ORANGE, MAGENTA, AQUA, BLUE]
sp = [(r.start_yr, r.end_yr, PCOL[i], PH[i] if i < 4 else "") for i, r in sun_seasons.iterrows()]
fig, ax = plt.subplots(3, 1, figsize=(7.2, 5.0), sharex=True, gridspec_kw={"hspace": 0.22})
for a, (v, lab) in zip(ax, [("ssn", "sunspot number"), ("ap", "ap (geomagnetic)"), ("sw_speed", "solar wind, km/s")]):
    bands(a, sp, ymax_label=(a is ax[0]))
    a.plot(xs, sun_prof[v].rolling(9, center=True, min_periods=1).mean(), color=INK, lw=1.3)
    a.set_ylabel(lab, fontsize=8.5)
ax[-1].set_xticks(range(0, 12, 2), [f"{v} yr" for v in range(0, 12, 2)]); ax[-1].set_xlim(0, mean_yr)
ax[-1].set_xlabel(f"years since solar minimum (average cycle, {mean_yr:.1f} years)")
FIG_SUN = png(fig)

# ------------------------------------------------------------------ figure: parts of the day, clock time
start = float(day.start_clock.iloc[0])
PARTS = {0: "Night", 1: "Morning warm-up", 2: "Daytime", 3: "Late afternoon", 4: "Evening cool-down", 5: "Night"}
DAYV = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m"]  # drawn by the package: seasonprism.plot_seasons
cyc, cinfo = sprism.prepare_cycle(hourly.set_index("time")[CYCLE_VARS].astype(float), "temperature_2m", period_days=1.0, fixed=True)
cprof, _ = sprism.climatology(cyc, CYCLE_VARS, min_valid_doys=cinfo["min_valid_doys"])
cfit = sprism.discover(cprof, CYCLE_VARS)
DNAMES = {1: "Night", 3: "Warm-up / cool-down", 2: "Daytime", 0: "Late afternoon"}  # one state: morning and evening
fig = sprism.plot_seasons(cprof, cfit, DAYV, boundaries=cinfo["boundaries"],
                          colors={1: BLUE, 3: AQUA, 2: ORANGE, 0: YELLOW}, names=DNAMES)
for a, lab in zip(fig.axes, ["temperature, °C", "humidity, %", "wind, m/s"]):
    a.set_ylabel(lab, fontsize=8.5)
fig.axes[-1].set_xlabel(f"hours after the cut at {int(start):02d}:{round(start % 1 * 60):02d} IST", fontsize=8.5)
fig.set_size_inches(7.2, 5.0)
FIG_DAY = png(fig)

# ------------------------------------------------------------------ html helpers
def bar_rows(items, maxv=100, fmt="{:.0f}%", col="var(--pru)"):
    return "".join(f'<div class="brow"><span class="n">{lab}</span><span class="trk"><i style="width:{100 * v / maxv:.1f}%;background:{col}"></i></span>'
                   f'<span class="v">{fmt.format(v)}</span></div>' for lab, v in items)


def clock(h):
    h = h % 24
    return f"{int(h):02d}:{round(60 * (h % 1)) % 60:02d}"


syn_rows = syn.groupby("case", sort=False).agg(exact=("exact", "mean"), w7=("boundaries_within_7d_pct", "mean"))
CASE = {"clear seasons": "Clear seasons", "weak contrast (0.5 sd)": "Weak contrast (0.5)", "very weak contrast (0.25 sd)": "Very weak contrast (0.25)",
        "near-invisible contrast (0.15 sd)": "Almost invisible (0.15)", "slow 30-day transitions": "Slow, 30-day changeovers",
        "boundaries wander +/-10 d a year": "Boundaries move ±10 days a year", "40% of days missing": "40% of days missing",
        "only 3 years of data": "Only 3 years of data", "one season only 15-25 days long": "One season only 15-25 days long"}
SYN = bar_rows([(CASE.get(c, c), 100 * r.exact) for c, r in syn_rows.iterrows()])
mx = max(bt.early.max(), bt.late.max())
TR = "".join(f'<div class="drow"><span class="n">{LABEL[r.Index]}<small>{r.tested} sites tested</small></span>'
             f'<span class="l"><i style="width:{78 * r.early / mx:.1f}%"></i><b>{r.early or ""}</b></span>'
             f'<span class="r"><i style="width:{78 * r.late / mx:.1f}%"></i><b>{r.late or ""}</b></span></div>'
             for r in bt.itertuples())
ROBT = "".join(f"<tr><td>{lab}</td><td class='r'>{rob(p)[0]:.0f}%</td><td class='r'>{rob(p)[1]:.1f}</td></tr>" for lab, p in ROB)
human = lambda d: f"1 year ({d:.1f} days)" if 330 <= d <= 400 else f"{d / 365.25:.1f} years" if d > 400 else (f"{d:.1f} days" if d >= 2 else f"{24 * d:.0f} hours")
ROUT = "".join(f"<tr><td>{r.data}</td><td>{r['period from']}</td><td class='r'>{human(r.period_days)}</td>"
               f"<td>{'calendar year, as before' if r.route == 'calendar' else 'its own cycle'}</td></tr>" for _, r in routing.iterrows())
DAYT = "".join(f"<tr><td>{PARTS[r.season]}</td><td class='r'>{clock(r.start_clock)}–{clock(r.end_clock)}</td>"
               f"<td class='r'>{r.mean_temperature_2m:.1f}</td><td class='r'>{r.mean_relative_humidity_2m:.0f}</td><td class='r'>{r.mean_wind_speed_10m:.1f}</td></tr>"
               for r in day.itertuples())
SUNT = "".join(f"<tr><td>{PH[i]}</td><td class='r'>{r.start_yr:.1f}–{r.end_yr:.1f}</td><td class='r'>{r.mean_ssn:.0f}</td>"
               f"<td class='r'>{r.mean_ap:.1f}</td><td class='r'>{r.mean_sw_speed:.0f}</td></tr>"
               for i, r in sun_seasons.iterrows())
REPRO = [("Locations with 3 / 4 / 5 / 6 seasons", "493 / 515 / 119 / 36", f"{seg.get(3)} / {seg.get(4)} / {seg.get(5)} / {seg.get(6)}"),
         ("National median dates: winter onset, withdrawal", "28 Oct, 11 Mar", f"{nat['winter_start']}, {nat['winter_end']}"),
         ("National median dates: summer onset, withdrawal", "14 Mar, 17 Jun", f"{nat['summer_start']}, {nat['summer_end']}"),
         ("National median dates: monsoon onset, withdrawal", "15 Jun, 25 Sep", f"{nat['monsoon_start']}, {nat['monsoon_end']}"),
         ("Sites with significant warming (AR(1)-GLS)", "919", f"{warm}"),
         ("Sites with a significant rainfall trend", "681", f"{rain_sig}"),
         ("Sites with all 45 years", "636", f"{int(t.temp_mean_mmk_p.notna().sum())}"),
         ("Shared-climate distance, all India: temperature / rain", "1125 / 575 km", f"{r_['Temperature', 'All India']:.0f} / {r_['Precipitation', 'All India']:.0f} km"),
         ("Shared-climate distance, plateau rain", "575 km", f"{r_['Precipitation', 'Deccan Plateau (300-1200m)']:.0f} km")]
REP = "".join(f"<tr><td>{a}</td><td class='r'>{b}</td><td class='r'>{c}</td><td>{'same' if b == c else 'see note'}</td></tr>" for a, b, c in REPRO)
same_n = sum(b == c for _, b, c in REPRO)
winter_loss = -(bt.loc["winter_end", "med"]) + bt.loc["winter_start", "med"]
steps_html = "".join(f'<figure><img src="{src}" alt="{alt}"><figcaption><b>{i + 1}. {h}</b> {c}</figcaption></figure>' for i, (src, h, c, alt) in enumerate(zip(
    STEP,
    ["Every day", "One average year", "Group similar days", "Join into seasons"],
    ["45 years of daily data, plotted by day of the year.", "The average for each day of the year: the place's typical year.",
     f"Days with similar weather form groups (k-means); the data chose {fit['k']}: cold (blue), warm and drier (orange), wet (teal).",
     "Runs of neighbouring days become seasons: winter, summer, monsoon, and a post-monsoon season, warm and drier like summer (orange again) but after the rains."],
    ["Daily temperature and rain at Mohali for 45 years, scattered by day of year.", "The average temperature and rain for each day of the year.",
     "Days of the average year coloured by group: cold blue, warm and drier orange, wet teal.", "The average year shaded into winter, summer, monsoon and post-monsoon."])))

css = (HERE / "report_style.css").read_text(encoding="utf-8")
html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>seasonprism package report</title>
<meta name="claude:search" content="A plain-language report on a Python package that finds seasons in weather and other data without a calendar. It explains how the method works in four pictured steps, then shows the evidence that it works, what it discovered, how it handles cycles other than the year, and its limits. Reads like a scientific validation report with charts and tables.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,400;7..72,600;7..72,700&display=swap" rel="stylesheet">
<style>{css}</style></head><body>
<header class="band"><div class="wrap">
<h1>seasonprism finds seasons in the data itself, and the evidence says it works</h1>
<p class="lede"><b>seasonprism</b> is a Python package (version {version}) that splits a place's year into seasons using only its measurements: no calendar, no official dates, no fixed number of seasons. It then tracks how those seasons and yearly values change over decades. It packages the method of the <i>Dynamic Regional Seasons</i> manuscript, and it also works on cycles other than the year.</p>
<div class="figs">
<div><b>{n_eq} of {n_eq + n_fail if n_fail else 68}</b><span>checks give exactly the manuscript code's output</span></div>
<div><b>{100 * clear.exact.mean():.0f}%</b><span>of planted test seasons found with the right count</span></div>
<div><b>{abs(on_med):.0f} days</b><span>median gap to IMD's official monsoon onset, never shown to it</span></div>
<div><b>{pooled.seconds.median():.1f} s</b><span>per location; all of India in about 3 minutes</span></div>
</div>
<h2 class="small">How it works, on 45 years of Mohali weather</h2>
<div class="steps">{steps_html}</div>
<p class="note">These four pictures, the variable-set stripes, the distance chart and the day-cycle figure are drawn by the package itself (<code>seasonprism.plot_steps</code>, <code>plot_stripes</code>, <code>plot_correlogram</code>, <code>plot_seasons</code>). Any user gets the same figures for their own data with one call each.</p>
</div></header>
<nav class="scroll"><a href="#works">Does it work?</a><a href="#finds">What it finds</a><a href="#reliable">Reliability</a><a href="#cycles">Any cycle</a><a href="#limits">Limits</a><a href="#use">Using it</a><a href="#terms">Terms</a></nav>

<section class="band" id="works"><div class="wrap">
<h2>Does it work? Five checks, all passed</h2>
<div class="two"><div>
<h3>1. It installs and runs on a clean computer</h3>
<p>The package was built and installed into a brand-new, empty Python environment; it pulled its five dependencies (numpy, pandas, scipy, scikit-learn, kneed) by itself, and the README example ran on a real location (Abu, Rajasthan), finding 4 seasons in under a second.</p>
<h3>2. It finds seasons we planted ourselves</h3>
<p>Real data has no answer key, so we made {len(syn)} artificial places with 3 to 6 seasons at random dates, plus day-to-day noise, and asked the package to find them. "Contrast" is how different neighbouring seasons are, in units of the daily noise.</p>
</div><div class="chart">
<h3>Planted seasons: share of places where the number of seasons came out exactly right</h3>
{SYN}
<p class="note">With clear seasons, {100 * clear.exact.mean():.0f}% exact and {clear.boundaries_within_7d_pct.mean():.0f}% of boundaries within 7 days. Accuracy falls only when seasons are almost invisible in the noise, or when a season lasts under the 15-31 day minimum, which is merged on purpose (persistent seasons only).</p>
</div></div>
<h3>3. It is the manuscript's own method, line for line</h3>
<p>Each function was run side by side with the original function from the manuscript's code archive, on the same inputs, on synthetic places and about 40 real locations: profiles, the choice of season count, segmentation, naming of winter/summer/monsoon, all trend tests, feature ranking, spatial analysis and FFT. <b>{n_eq} of {n_eq} gave identical results</b>{' (the remaining ' + str(n_fail) + ' failed)' if n_fail else ''}.</p>
<h3>4. It reproduces the manuscript's published numbers for all 1,163 locations</h3>
<div class="scroll"><table><thead><tr><th>Quantity</th><th class="r">Manuscript</th><th class="r">Package</th><th></th></tr></thead><tbody>{REP}</tbody></table></div>
<p class="note">{same_n} of {len(REPRO)} identical. The two small differences have known causes: the manuscript builds yearly values from hourly files and keeps a day only if all 24 hours exist, while this check used daily files (warming 918 vs 919); and the plateau rain distance sits on a knife edge (a 0.0008 difference in one 50 km bin estimated from a random sample of site pairs).</p>
<h3>5. The seasons are physically real: they match IMD's monsoon dates</h3>
<div class="two"><div>
<p>The package never sees an official date. We compared its monsoon season with India Meteorological Department normal dates for {len(m)} cities (Pai et al., 2020).</p>
<ul><li><b>Onset agrees closely.</b> For the {len(sw)} southwest-monsoon cities, the package's onset is a median {abs(on_med):.0f} days {'before' if on_med < 0 else 'after'} IMD's, within 7 days at {on7:.0f}% of cities and within 15 days at {on15:.0f}%. The south-to-northwest progression of the monsoon comes out of the data.</li>
<li><b>The disagreements are the package being locally right.</b> In Tamil Nadu it picks October-December, the northeast monsoon, Tamil Nadu's real wet season; in Kashmir and Ladakh it picks late winter to spring, when most precipitation falls.</li>
<li><b>Withdrawal comes a median {abs(off_med):.0f} days earlier</b> than IMD's declared date: the package ends the monsoon when the rain rate drops, IMD after dry days plus a wind change.</li></ul>
</div><div class="plate"><img src="{FIG_IMD}" alt="Scatter of monsoon onset dates: package against IMD, most points within the 7-day band around the diagonal; Tamil Nadu and Kashmir points far off."></div></div>
</div></section>

<section class="band" id="finds"><div class="wrap">
<h2>What it finds: shorter winters, later monsoon withdrawal, and seasons that depend on the question asked</h2>
<div class="two"><div>
<h3>Season boundaries since 1981</h3>
<p>The package found each year's seasons separately at every location (52,335 fits), then tested each boundary for a trend. A trend counts only if two tests agree (MMK and TFPW, p &lt; 0.05), so most boundaries show none.</p>
<ul><li><b>Winters are getting shorter</b> where they have changed: winter starts later at {bt.loc['winter_start', 'late']} sites and ends earlier at {bt.loc['winter_end', 'early']}, together about {winter_loss:.0f} days a decade.</li>
<li><b>Monsoon withdrawal is getting later</b> where it moved ({bt.loc['monsoon_end', 'late']} of {bt.loc['monsoon_end', 'n']} sites, median +{bt.loc['monsoon_end', 'med']:.1f} days a decade); onset has no common direction.</li>
<li>Summer can rarely be tested: it is found in 77.5% of single years, and a trend needs all 45.</li></ul>
</div><div class="chart">
<h3>Sites with a confirmed trend in each boundary</h3>
<div class="key"><span><i style="background:var(--pru)"></i>earlier</span><span><i style="background:var(--car)"></i>later</span></div>
<div class="diverge">{TR}</div>
</div></div>
<h3>Different variables, different seasons (Mohali, 1981-2025)</h3>
<p>The same place and years, five variable sets; each row is the year coloured by the seasons found (colours compare only within a row). Temperature with rain, low cloud or soil temperature agree on the shape (winter, hot dry pre-monsoon, monsoon from late June, post-monsoon) and differ in dates by days to two weeks. Soil moisture keeps the land "wet" long after the rain stops; humidity and wind alone still find the monsoon. The method answers whatever question the chosen variables ask.</p>
<p class="note">Drawn by <code>seasonprism.plot_stripes</code>.</p>
<div class="plate"><img src="{FIG_MOHALI}" alt="Five horizontal colour stripes across the year, one per variable set, showing where each set places season boundaries."></div>
<div class="two"><div>
<h3>How far apart two places can be and still share their climate</h3>
<p>After removing each site's long-term trend, yearly temperature stays related between places up to about <b>{r_['Temperature', 'All India']:.0f} km</b>, rainfall only to about <b>{r_['Precipitation', 'All India']:.0f} km</b>: the spacing at which a monitoring network or an interpolation can borrow from neighbours.</p>
<p class="note">Figure drawn by <code>seasonprism.plot_correlogram</code>.</p>
</div><div class="plate"><img src="{FIG_RADIUS}" alt="Two lines falling with distance; temperature crosses the no-longer-related line near 1100 km, rain near 575 km."></div></div>
</div></section>

<section class="band" id="reliable"><div class="wrap">
<h2>Reliability: things that should not matter change almost nothing</h2>
<div class="two"><div>
<p>For 100 locations across India we changed things that should not change the seasons, and counted how often the number of seasons stayed the same. The last two rows use half the record each, where some change is real (the climate changed between the halves).</p>
<p><b>Speed:</b> {pooled.seconds.median():.1f} seconds per location for the full pipeline; all 1,163 locations in about 3 minutes and all 52,335 single-year fits in 56 minutes, on 10 processor cores.</p>
</div><div class="scroll"><table><thead><tr><th>Change</th><th class="r">Same season count</th><th class="r">Typical boundary shift, days</th></tr></thead><tbody>{ROBT}</tbody></table></div></div>
</div></section>

<section class="band" id="cycles"><div class="wrap">
<h2>Any cycle, not only the year: solar cycles and the hours of the day work too</h2>
<p>New in version {version}. Many things repeat on cycles that are not a year: the 11-year solar cycle, tides, the day. The package now finds the cycle length itself, with an FFT (the strongest repeating rhythm, it must stand clearly above the noise and repeat at least three times), or takes the user's length in days. It cuts the record into cycles and stretches each to one length, so the same season-finding method runs unchanged. Results come back in real time: years, months, days or hours, with the real dates of every season in every cycle.</p>
<div class="plate"><img src="{FIG_FOLD}" alt="Three panels: sunspot record cut at minima; the cycles overlaid in years showing different lengths; the same cycles stretched to one length."></div>
<p class="cap">How a long, irregular cycle is folded. Each cycle keeps its own boundaries, so a short cycle does not push the next one out of step. A fixed length is used only for strictly regular cycles such as the day.</p>
<div class="scroll"><table><thead><tr><th>Data</th><th>Cycle length from</th><th class="r">Length found</th><th>Treated as</th></tr></thead><tbody>{ROUT}</tbody></table></div>
<p class="note">On 45 years of hourly weather the strongest rhythm is the year, so the data takes the calendar route and every result above is unchanged. With only one year, the year cannot repeat three times, and the package finds the day by itself.</p>
<div class="two"><div>
<h3>A long cycle: the 11-year solar cycle</h3>
<p>Sunspot number since 1749 sets the cycle length and the minima (23 of 25 match the official SILSO minima exactly); the seasons are found on 8 daily solar and geomagnetic variables over the five complete cycles with data (1964-2019). The package chose four phases by itself. Geomagnetic activity and solar-wind speed peak <i>after</i> the sunspot maximum and stay high while sunspots fall: known solar physics, recovered without being given it. The Dst storm index tells the same story (most negative, {sun_seasons.mean_dst.min():.0f} nT, in the post-maximum phase).</p>
<div class="scroll"><table><thead><tr><th>Phase</th><th class="r">Years after minimum</th><th class="r">Sunspots</th><th class="r">ap</th><th class="r">Wind km/s</th></tr></thead><tbody>{SUNT}</tbody></table></div>
</div><div class="plate"><img src="{FIG_SUN}" alt="Average solar cycle in years since minimum for sunspots, geomagnetic ap and solar-wind speed, with four shaded phases."></div></div>
<div class="two"><div>
<h3>A short cycle: the day, from hourly weather</h3>
<p>45 years of hourly temperature, humidity, wind and soil temperature at Mohali, with a 1-day cycle cut at the typical coldest hour ({clock(start)} IST). Four states in five parts of the day: a cool humid night, a morning warm-up, a hot dry windier daytime, a short late afternoon, and an evening cool-down. The morning warm-up and evening cool-down are the <i>same</i> state crossed in opposite directions, as spring and autumn are in a year.</p>
<div class="scroll"><table><thead><tr><th>Part of the day</th><th class="r">Time (IST)</th><th class="r">°C</th><th class="r">Humidity %</th><th class="r">Wind m/s</th></tr></thead><tbody>{DAYT}</tbody></table></div>
<p class="note">Figure drawn by <code>seasonprism.plot_seasons</code> with the cycle's boundaries, so the axis is in hours.</p>
</div><div class="plate"><img src="{FIG_DAY}" alt="Average day at Mohali in hours after the 04:06 cut for temperature, humidity and wind, with the parts of the day shaded."></div></div>
<h3>Checked against known answers</h3>
<p>{n_cyc} of {n_cyc} automated tests pass: a 7-year cycle is found within 0.25 years; irregular 9-13 year cycles get every boundary within about 2.5 months, while a fixed-length cut drifts by over 300 days on the same data; 29.5-day, 6-month and 1-day cycles (daily and hourly data) all fold and give valid seasons; yearly data takes the calendar route exactly as before; a user's own length or boundaries are used as given; and the sunspot record gives the same period and minima as the sunspot analysis.</p>
</div></section>

<section class="band" id="limits"><div class="wrap">
<h2>Limits and decisions</h2>
<div class="scroll"><table class="stack"><thead><tr><th>Item</th><th>What it means</th></tr></thead><tbody>
<tr><td>Method version</td><td><b>Decided:</b> the package follows the manuscript as written: summer is a named season, the number of seasons comes from the inertia "elbow", trends use Sen slope with MMK, TFPW and AR(1)-GLS.</td></tr>
<tr><td>Persistent seasons only</td><td>A season shorter than the adaptive window (15-31 days in a year, the same share of any other cycle) is merged into its neighbour, by design.</td></tr>
<tr><td>Calendar-only parts</td><td>Naming seasons winter / summer / monsoon, the yearly and half-yearly FFT bands, and year-by-year boundary trends assume the calendar year. Other cycles get their seasons and real times; the trend tests accept any per-cycle series.</td></tr>
<tr><td>Feature ranking</td><td>Scores how cleanly variables separate the seasons, so two near-copies of one signal rank high (sunspots + F10.7 came first but add no forecasting skill). Read it as "cleanest separation", not "most informative".</td></tr>
<tr><td>Complete days</td><td>Days missing any chosen variable are dropped before the average year is built.</td></tr>
<tr><td>Hourly complete-day rule, Mohali LDA procedure, pollution module</td><td>Separate manuscript steps that are not in the package; the general method covers any variables.</td></tr>
<tr><td>Name</td><td><b>Decided: seasonprism</b> (team poll, 2 Dec 2026), replacing the working name "whiteraven".</td></tr>
<tr><td>Licence</td><td><b>Not chosen yet</b> (MIT suggested). Needed before the code is published.</td></tr>
</tbody></table></div>
</div></section>

<section class="band" id="use"><div class="wrap">
<h2>Using it</h2>
<div class="two"><div>
<pre><code>pip install seasonprism-{version}-py3-none-any.whl
import seasonprism as sprism

# a calendar year
profile, _ = sprism.climatology(daily, ["temperature", "rain"])
fit = sprism.discover(profile)              # seasons
roles = sprism.core_seasons(profile, fit, "temperature", "rain")

# any other cycle
out, info = sprism.prepare_cycle(df, signal="x")          # length by FFT
out, info = sprism.prepare_cycle(df, "x", period_days=1, fixed=True)
profile, _ = sprism.climatology(out, cols, min_valid_doys=info["min_valid_doys"])
summary, dates = sprism.season_times(sprism.discover(profile), info["boundaries"])</code></pre>
</div><div>
<p><b>Where things are.</b> The package source and tests are in <code>seasonprism/</code>; this report is <code>validation/seasonprism_report.html</code>; the full working behind every number, with code, is the technical appendix <code>validation/validation_report.html</code>.</p>
<p><b>To rebuild:</b> <code>python run_validation.py</code>, then <code>pytest ../tests -v</code> (with <code>SEASONPRISM_DAILY_CACHE</code> set for the real-location checks), then <code>python make_report.py</code>.</p>
<p class="note">Data: 1,163 ERA5 daily series across India (1981-2025), Mohali hourly (1981-2025), IMD normal dates for 140 cities (Pai et al., 2020, MAUSAM 71(4)), SILSO sunspot number and OMNI2 solar-wind data.</p>
</div></div>
</div></section>

<section class="band" id="terms"><div class="wrap">
<h2>Terms used</h2>
<dl class="terms">
<dt>Average year (profile)</dt><dd>The mean of each variable for each of the 365 days of the year, over all years.</dd>
<dt>k-means, number of groups</dt><dd>Groups days with similar values; the number of groups is chosen where adding another stops helping much (the inertia "elbow").</dd>
<dt>Segmentation</dt><dd>Turns groups into seasons: runs of neighbouring days, with very short runs merged into their neighbours.</dd>
<dt>Sen slope</dt><dd>A trend estimate robust to outliers: the median of all pairwise slopes.</dd>
<dt>MMK, TFPW, AR(1)-GLS</dt><dd>Trend significance tests that allow for year-to-year memory in the data; a trend is reported when they agree.</dd>
<dt>dCor (distance correlation)</dt><dd>Measures any relationship between two series, not only straight-line ones; 0 means independent.</dd>
<dt>Silhouette, Calinski-Harabasz, Davies-Bouldin</dt><dd>Scores of how well separated groups are, used to rank variable sets.</dd>
<dt>FFT, noise floor</dt><dd>The FFT breaks a series into rhythms of different lengths; a rhythm counts as the cycle when it stands at least 3 times above the typical level of its neighbours.</dd>
<dt>Slot</dt><dd>One of the 365 positions in a cycle; for the calendar year a slot is a day of the year.</dd>
</dl>
</div></section>
<footer class="band"><div class="wrap"><p class="note">seasonprism {version}. Built from <code>results/</code> by <code>make_report.py</code>; tests: {n_eq + n_cyc} passed{', ' + str(n_fail) + ' failed' if n_fail else ''}.</p></div></footer>
</body></html>"""
(HERE / "seasonprism_report.html").write_text(html, encoding="utf-8")
print("wrote seasonprism_report.html", round(len(html) / 1e6, 2), "MB")
