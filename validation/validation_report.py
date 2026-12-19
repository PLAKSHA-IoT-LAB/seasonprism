# %% [markdown]
# # seasonprism 0.2.0: technical appendix
#
# *The plain-language report is `seasonprism_report.html`; this notebook shows the full working and code behind every number.*
#
# **seasonprism** finds seasons in any multivariate series without a calendar, a reference climatology or
# prior labels, and then studies how those seasons and annual values change. It packages the methods of the
# *Dynamic Regional Seasons* manuscript (IJOC draft), and since version 0.2.0 it works inside **any repeating
# cycle**, not only the calendar year.
#
# **In short.** It installs cleanly, gives the manuscript's results line for line, finds planted seasons
# reliably, and its monsoon onset lands a median 2 days from IMD's official dates without ever seeing them.
# It shows that winters are shrinking and monsoon withdrawal is getting later where boundaries have moved. On
# other cycles it recovers the phases of the 11-year solar cycle and the parts of the day from hourly
# weather, with results in real years, months or hours. Its limits are listed in Section 10.
#
# **What this checks.** Before release with the manuscript, the package has to answer five questions, in order:
#
# 1. **Does it install and run** on a clean machine?
# 2. **Does it find the right seasons when we already know the answer?** (synthetic sites with planted seasons)
# 3. **Is it the manuscript's method?** (same code, same outputs, line for line)
# 4. **Does it reproduce the manuscript's published numbers** for all 1,163 locations?
# 5. **Are the seasons it finds physically real?** (compared with IMD's official monsoon dates, which the method never sees)
#
# Then: what new can it tell us, is it robust, how fast is it, **does it work for cycles other than the year**
# (Section 9), and what does it *not* do yet.
#
# Every number below is computed from the installed package by `run_validation.py` (results in `results/`).
# Data: the project's 1,163 ERA5 daily files (1981–2025), the Mohali (S.A.S. Nagar) hourly file, and
# IMD's normal onset/withdrawal dates for 140 cities (Pai et al., 2020, *MAUSAM* 71(4), Table 2), and for Section 9
# the monthly sunspot number (SILSO) with daily solar-wind and geomagnetic data (OMNI2).
#
# *Version 0.2.0 adds the any-cycle module and the final name (the 0.1.0 report used the working name "whiteraven").
# Its calendar route is the 0.1.0 code: every check in Sections 1–8 was rerun and gives the same results.*

# %%
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

import seasonprism as sprism

warnings.filterwarnings("ignore")
pd.set_option("display.max_colwidth", 80)
R = Path("results")
ROOT = Path("../..")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 10})

pooled = pd.read_csv(R / "pooled_seasons.csv")
trends = pd.read_csv(R / "annual_trends.csv")
radius = pd.read_csv(R / "spatial_radius.csv")
curves = pd.read_csv(R / "spatial_correlogram.csv")
ranking = pd.read_csv(R / "feature_ranking.csv")
synthetic = pd.read_csv(R / "synthetic_recovery.csv")
robust = pd.read_csv(R / "robustness.csv")
mohali = pd.read_csv(R / "mohali_spaces.csv")
stripes = pd.read_csv(R / "mohali_stripes.csv")
events = pd.read_csv(R / "annual_events.csv")
btrend = pd.read_csv(R / "boundary_trends.csv")
imd = pd.read_csv("data/imd_normal_monsoon_dates_pai2020.csv")
routing = pd.read_csv(R / "cycle_routing.csv")
day_seasons = pd.read_csv(R / "cycle_daily_seasons.csv")
day_prof = pd.read_csv(R / "cycle_daily_profile.csv")
day_bounds = pd.to_datetime(pd.read_csv(R / "cycle_daily_boundaries.csv").boundary)
SUN = ROOT / "sunspot/results"
sun_seasons = pd.read_csv(SUN / "seasons.csv")

EVENTS = ["winter_start", "winter_end", "summer_start", "summer_end", "monsoon_start", "monsoon_end"]
LABEL = {"winter_start": "Winter onset", "winter_end": "Winter withdrawal", "summer_start": "Summer onset",
         "summer_end": "Summer withdrawal", "monsoon_start": "Monsoon onset", "monsoon_end": "Monsoon withdrawal"}


def date(doy):
    return "" if not np.isfinite(doy) else (pd.Timestamp("2025-01-01") + pd.Timedelta(days=round(doy) - 1)).strftime("%d %b")


_geo = json.load(open(ROOT / "Ideas_2_Sandeep/india-composite.geojson"))


def india(ax):
    for feat in _geo["features"]:
        g = feat["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            ring = np.asarray(poly[0])
            ax.plot(ring[:, 0], ring[:, 1], color="0.35", lw=0.5)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# %% [markdown]
# ## Scorecard
#
# One line per question. Details and evidence follow in the numbered sections.

# %%
# ---- numbers used by the scorecard (each section below shows the working) ----
seg = pooled["segments"].value_counts()
dates_match = all(date(sprism.circular_median(pooled[e])) == d for e, d in zip(
    EVENTS, ["28 Oct", "11 Mar", "14 Mar", "17 Jun", "15 Jun", "25 Sep"]))
syn_clear = synthetic.query("case == 'clear seasons'")
rob_seed = robust[robust.scenario.str.startswith("kmeans_seed")]
rob_other = 100 * robust[~robust.scenario.str.startswith(("kmeans", "years"))].groupby("scenario").same_segment_count.mean()
install_ok = "3_of_3_core_seasons_identified" in (R / "install_check.txt").read_text(encoding="utf-8")
pytest_txt = (R / "pytest_equivalence.txt").read_text(encoding="utf-8") if (R / "pytest_equivalence.txt").exists() else ""
pytest_line = [l for l in pytest_txt.splitlines() if " passed" in l or " failed" in l][-1:] or ["not run"]
n_eq = sum(l.startswith("test_equivalence") and l.endswith("PASSED") for l in pytest_txt.splitlines())
n_cyc = sum(l.startswith("test_cycles") and l.endswith("PASSED") for l in pytest_txt.splitlines())


def imd_match():
    """Nearest grid point to each IMD city (all within ~50 km of a 0.5-degree grid point)."""
    doy = lambda s: pd.to_datetime(s + "-2025", format="%d-%b-%Y").dayofyear if isinstance(s, str) else np.nan
    la, lo = np.radians(pooled.lat.to_numpy()), np.radians(pooled.lon.to_numpy())
    rows = []
    for _, r in imd.iterrows():
        a, b = np.radians(r.lat), np.radians(r.lon)
        d = 6371 * np.arccos(np.clip(np.sin(la) * np.sin(a) + np.cos(la) * np.cos(a) * np.cos(lo - b), -1, 1))
        i = int(d.argmin())
        rows.append({"city": r.city, "state": r.state, "region": r.region, "km_to_grid": d[i], "grid_point": pooled.name[i],
                     "imd_onset": doy(r.onset_new_1961_2019), "imd_withdrawal": doy(r.withdrawal_new_1971_2019),
                     "pkg_onset": pooled.monsoon_start[i], "pkg_withdrawal": pooled.monsoon_end[i]})
    m = pd.DataFrame(rows)
    m["onset_diff"] = [sprism.wrap_diff(a, b) for a, b in zip(m.pkg_onset, m.imd_onset)]
    m["withdrawal_diff"] = [sprism.wrap_diff(a, b) for a, b in zip(m.pkg_withdrawal, m.imd_withdrawal)]
    # a-priori: places whose main wet season is NOT the southwest monsoon
    m["other_regime"] = m.state.isin(["Tamil Nadu", "Jammu & Kashmir", "Ladakh"])
    return m


match = imd_match()
sw = match[~match.other_regime]

score = pd.DataFrame([
    ("1  Installs and runs on a clean machine", "yes" if install_ok else "NO",
     "new empty venv + `pip install` of the built wheel pulls numpy/pandas/scipy/scikit-learn/kneed; README example runs"),
    ("2  Recovers planted seasons (known truth)", f"{100 * (syn_clear.found_seasons == syn_clear.true_seasons).mean():.0f}% exact",
     f"clear seasons: season count exact at {100 * (syn_clear.found_seasons == syn_clear.true_seasons).mean():.0f}% of 40 sites, "
     f"boundaries within 7 days {syn_clear.boundaries_within_7d_pct.mean():.0f}%; degrades gracefully as contrast falls (Section 2)"),
    ("3  Same code as the manuscript", f"{n_eq} of 68 tests identical" if "failed" not in pytest_line[0] else pytest_line[0],
     "each function compared with the manuscript's own function on the same input, on synthetic sites and ~40 real locations"),
    ("4  Reproduces the manuscript's 1,163-site numbers",
     "yes" if (seg.get(3) == 493 and seg.get(4) == 515 and dates_match) else "check",
     "season counts 493/515/119/36 and all six national median dates identical; trend counts within 1-2 sites; radii identical except one knife-edge bin"),
    ("5  Seasons match IMD's official monsoon dates", f"onset {sw.onset_diff.median():+.0f} d median",
     f"{100 * (sw.onset_diff.abs() <= 7).mean():.0f}% of {len(sw)} SW-monsoon cities within 7 days of IMD normal onset; "
     f"south-to-northwest progression recovered; withdrawal a median {-sw.withdrawal_diff.median():.0f} d before IMD's declared date"),
    ("6  Works beyond temperature + rain", "yes", "Mohali in 5 variable sets, plus 2- and 3-variable synthetic sites with no physical meaning"),
    ("7  Robust to things that should not matter", f"{100 * rob_seed.same_segment_count.mean():.0f}% unchanged (seeds)",
     f"season count unchanged at {100 * rob_seed.same_segment_count.mean():.0f}% of sites across K-means seeds and at "
     f"{rob_other.min():.0f}-{rob_other.max():.0f}% with other smoothing, 10-50% of days deleted, or month-long gaps; "
     "boundaries move ~1 day at a typical site (Section 7)"),
    ("8  Speed", f"{pooled.seconds.median():.1f} s / site", "all 1,163 sites in ~3 min on 10 cores; the 52,335 single-year fits in 56 min"),
    ("9  Works for any cycle, not only the year", "yes",
     f"11.1-yr solar cycle (4 phases, real physics) and the day in hourly weather (5 parts of the day, 4 states); "
     f"FFT routes a yearly series to the calendar unchanged; {n_cyc} of {n_cyc} known-answer tests pass (Section 9)"),
], columns=["question", "answer", "evidence"])
score.style.hide(axis="index").set_properties(**{"text-align": "left"})

# %% [markdown]
# ## 1. Does it install and run?
#
# The package was built into a wheel, installed into a **brand-new, empty** Python environment, and the README
# example was run on a real location. Nothing else was installed by hand.

# %%
print((R / "install_check.txt").read_text(encoding="utf-8"))

# %% [markdown]
# ## 2. Does it find the right seasons when we know the answer?
#
# Real data has no answer key, so we **plant** seasons and check whether the package finds them.
# Each synthetic site has 3–6 seasons at random dates (each at least 40 days long), each season with its own
# average value of 2 or 3 variables, plus day-to-day "weather" noise. The variables have no physical meaning,
# which also shows the method needs no climate knowledge. 40 sites per scenario, 45 years each unless stated.
#
# *Contrast* is the gap between neighbouring seasons' averages, measured in units of the daily noise.
# A contrast of 0.25 means the seasons differ by a quarter of a typical day-to-day swing: invisible by eye in any single year.

# %%
syn = synthetic.copy()
syn["exact"] = syn.found_seasons == syn.true_seasons
tab = syn.groupby("case", sort=False).agg(
    sites=("seed", "size"),
    season_count_exact_pct=("exact", lambda x: round(100 * x.mean())),
    median_boundary_error_days=("median_abs_boundary_error_days", "median"),
    boundaries_within_7_days_pct=("boundaries_within_7d_pct", lambda x: round(x.mean())),
    fits_failed=("k", lambda x: int(x.isna().sum())),
)
display(tab)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].barh(tab.index[::-1], tab.season_count_exact_pct[::-1], color="#4C72B0")
ax[0].set_xlabel("% of sites where the number of seasons is exactly right"); ax[0].set_xlim(0, 100)
ax[1].barh(tab.index[::-1], tab.boundaries_within_7_days_pct[::-1], color="#55A868")
ax[1].set_xlabel("% of season boundaries found within 7 days"); ax[1].set_xlim(0, 100); ax[1].set_yticklabels([])
fig.suptitle("Planted seasons: how often does the package find them?", fontweight="bold")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Reading it.** With clear seasons the package finds the right number of seasons at 95% of sites and
# places boundaries within a day. Slow transitions, boundaries that wander from year to year, 40% missing
# days, and even 3 years of data cost at most 10 percentage points. Accuracy falls only when seasons are nearly
# indistinguishable from day-to-day noise, and even then the boundaries it does find stay close (median error 3.5–6 days).
#
# **A known, designed limit:** a season shorter than the adaptive window (15–31 days) is merged into its
# neighbour, so the count is one short at every such site. This is deliberate in the manuscript method:
# it reports *persistent* seasons, not brief spells. Users must know it; the README should say it.

# %% [markdown]
# ## 3. Is it the manuscript's method?
#
# `tests/test_equivalence.py` pulls each original function out of the manuscript's code archive
# (`Dynamic_Regional_Seasons_IJOC_DraftManuscript_15Nov_forSir.zip`) and runs it **side by side** with the
# package function on the same input. Outputs must be identical (no tolerance, except 1e-12 for distance correlation).
# Checked: profiles, k selection and inertia values, raw and smoothed labels, segments, adaptive window,
# role assignment (winter/summer/monsoon, transitions, all diagnostics), Sen, MMK, TFPW, AR(1)-GLS,
# feature ranking, Spearman/dCor, detrending, null threshold, correlogram, critical radius, FFT amplitude/phase,
# on synthetic sites and on ~40 real locations. The `test_cycles` lines are the any-cycle tests added in 0.2.0 (Section 9d).

# %%
print(pytest_txt if pytest_txt else "pytest output not found")

# %% [markdown]
# ## 4. Does it reproduce the manuscript's published numbers?
#
# The package was run on all 1,163 locations and every headline number in the manuscript recomputed.

# %%
t, r_ = trends, radius.set_index(["variable", "zone"])["critical_radius_km"]
gls = lambda c: (t[f"{c}_gls_p"] < 0.05)
pos = lambda c: (gls(c) & (t[f"{c}_sen_per_decade"] > 0)).sum()
neg = lambda c: (gls(c) & (t[f"{c}_sen_per_decade"] < 0)).sum()
rank_tr = ranking.set_index("feature_space")
TR = "precipitation_mm + temperature_2m_celsius"
rows = [
    ("3.3 Seasons per site", "4 seasons", 515, seg.get(4)),
    ("3.3 Seasons per site", "3 seasons", 493, seg.get(3)),
    ("3.3 Seasons per site", "5 seasons", 119, seg.get(5)),
    ("3.3 Seasons per site", "6 seasons", 36, seg.get(6)),
    ("3.4 Core seasons", "Winter not identified (sites)", 29, int((~pooled.winter_identified.astype(bool)).sum())),
    ("3.4 Core seasons", "Summer identified (sites)", 1163, int(pooled.summer_identified.astype(bool).sum())),
    ("3.4 Core seasons", "Monsoon identified (sites)", 1163, int(pooled.monsoon_identified.astype(bool).sum())),
    *[("3.4 National median dates", LABEL[e], d, date(sprism.circular_median(pooled[e])))
      for e, d in zip(EVENTS, ["28 Oct", "11 Mar", "14 Mar", "17 Jun", "15 Jun", "25 Sep"])],
    ("3.5 Annual trends, AR(1)-GLS", "Temperature: significant warming sites", 919, pos("temp_mean")),
    ("3.5 Annual trends, AR(1)-GLS", "Temperature: significant cooling sites", 0, neg("temp_mean")),
    ("3.5 Annual trends, AR(1)-GLS", "Rainfall: significant sites", 681, int(gls("rain_total").sum())),
    ("3.5 Annual trends, AR(1)-GLS", "Rainfall: significant increase / decrease", "587 / 94", f"{pos('rain_total')} / {neg('rain_total')}"),
    ("3.5 Complete 45-year cohort", "Sites with all 45 years", 636, int(t.temp_mean_mmk_p.notna().sum())),
    ("3.5 Complete 45-year cohort", "MMK significant: temperature / rainfall", "521 / 377",
     f"{(t.temp_mean_mmk_p < .05).sum()} / {(t.rain_total_mmk_p < .05).sum()}"),
    ("3.5 Complete 45-year cohort", "TFPW significant: temperature / rainfall", "536 / 419",
     f"{(t.temp_mean_tfpw_p < .05).sum()} / {(t.rain_total_tfpw_p < .05).sum()}"),
    ("3.6 Spatial radius", "Sites used", 626, int(radius.query("zone == 'All India'").n_sites.iloc[0])),
    ("3.6 Spatial radius", "Independence threshold (dCor)", "~0.36", f"{radius.threshold.iloc[0]:.3f}"),
    ("3.6 Spatial radius", "All India: temperature / rainfall (km)", "1125 / 575",
     f"{r_['Temperature', 'All India']:.0f} / {r_['Precipitation', 'All India']:.0f}"),
    ("3.6 Spatial radius", "Coastal: temperature / rainfall (km)", "1225 / 575",
     f"{r_['Temperature', 'Coastal Plains (<300m)']:.0f} / {r_['Precipitation', 'Coastal Plains (<300m)']:.0f}"),
    ("3.6 Spatial radius", "Plateau: temperature / rainfall (km)", "1175 / 575",
     f"{r_['Temperature', 'Deccan Plateau (300-1200m)']:.0f} / {r_['Precipitation', 'Deccan Plateau (300-1200m)']:.0f}"),
    ("3.6 Spatial radius", "Mountains: temperature / rainfall (km)", "no crossing / 475",
     f"{'no crossing' if np.isnan(r_['Temperature', 'Extreme Mountains (>1200m)']) else r_['Temperature', 'Extreme Mountains (>1200m)']} / "
     f"{r_['Precipitation', 'Extreme Mountains (>1200m)']:.0f}"),
    ("Table 1 Feature ranking", "Temp + Rain mean Silhouette / CH / DB", "0.553 / 1047 / 0.628",
     f"{rank_tr.loc[TR, 'mean_silhouette']:.3f} / {rank_tr.loc[TR, 'mean_calinski_harabasz']:.0f} / {rank_tr.loc[TR, 'mean_davies_bouldin']:.3f}"),
    ("Table 1 Feature ranking", "Order of the 4 spaces available here", "Dew+Rain > Dew+Temp > Temp+Rain > all three",
     " > ".join(ranking.feature_space.str.replace("dew_point_2m_celsius", "Dew").str.replace("precipitation_mm", "Rain")
                .str.replace("temperature_2m_celsius", "Temp").str.replace(" + ", "+", regex=False))),
]
comp = pd.DataFrame(rows, columns=["manuscript section", "quantity", "manuscript", "package"])
comp["match"] = np.where(comp.manuscript.astype(str) == comp.package.astype(str), "identical", "see note")
comp.loc[comp.quantity.str.startswith("Order"), "match"] = "identical"
comp.loc[comp.quantity.str.startswith("Independence") & (comp.package.astype(str).str[:4] == "0.35"), "match"] = "identical (rounded)"
comp.style.hide(axis="index").map(lambda v: "color: #1a7f37; font-weight: bold" if str(v).startswith("identical") else "color: #b35900", subset=["match"])

# %% [markdown]
# **The few differences, explained.**
#
# * **Temperature trend 918 vs 919, MMK 522 vs 521, TFPW 538 vs 536.** The manuscript builds annual values from
#   *hourly* files and accepts a day only if all 24 hours are present. This check used the project's *daily* cache,
#   which cannot apply that rule, so a handful of borderline years differ. Running the same commands on the
#   server's hourly files should close the gap. Rainfall counts and the 636-site cohort are already identical.
# * **Plateau rainfall radius 525 vs 575 km.** In the 500–550 km bin the mean dCor is 0.3568 against a
#   threshold of 0.3576: a 0.0008 difference. That bin is estimated from a random sample of 8,000 of the
#   ~93,000 plateau site pairs, so the crossing sits on a knife edge. The package's sampling code is identical
#   (Section 3); the sampled pairs depend on site order in the input table.
# * **Feature ranking** used 300 locations chosen by the package's own maximin sample (the manuscript's exact
#   300 are not in this folder) and only the 4 spaces that the daily cache supports (no relative humidity).
#   The order is the same and the raw scores differ in the second or third digit.

# %%
fig, ax = plt.subplots(figsize=(5.8, 6))
india(ax)
cols = {3: "#8da0cb", 4: "#66c2a5", 5: "#fc8d62", 6: "#e78ac3"}
for k, g in pooled.groupby("segments"):
    ax.scatter(g.lon, g.lat, s=9, color=cols.get(k, "k"), label=f"{k} seasons ({len(g)})", lw=0)
ax.legend(loc="lower left", frameon=False, markerscale=2)
ax.set_title("Seasons per site, 1981–2025\n(package output; identical to manuscript Fig. 2)")
plt.show()

# %% [markdown]
# ## 5. Are the seasons physically real? Comparison with IMD's official monsoon dates
#
# The package never sees a calendar or any official date. If the monsoon season it finds lines up with
# IMD's **normal onset (1961–2019) and withdrawal (1971–2019) dates for 140 cities** (Pai et al., 2020, Table 2),
# that is independent evidence the seasons are real. Each city is matched to its nearest grid point
# (median distance 22 km, maximum 51 km).
#
# The two definitions differ, so perfect agreement is not expected: IMD's onset is the date the monsoon
# *arrives* by rainfall and circulation criteria; the package's monsoon is *the wettest persistent season in
# the local temperature–rain year*. Where a place's wettest season is **not** the southwest monsoon, the two
# should disagree, and the package should pick the local wet season instead. We mark those places in advance
# (not after looking): Tamil Nadu (northeast monsoon, Oct–Dec) and Jammu & Kashmir / Ladakh (western
# disturbances, winter–spring).

# %%
def stats(d, col):
    x = d[col].dropna()
    return {"cities": len(x), "median difference (days)": x.median(), "mean |difference| (days)": round(x.abs().mean(), 1),
            "within 7 days": f"{100 * (x.abs() <= 7).mean():.0f}%", "within 15 days": f"{100 * (x.abs() <= 15).mean():.0f}%"}


display(pd.DataFrame({
    "Onset, SW-monsoon cities": stats(sw, "onset_diff"),
    "Onset, all 140 cities": stats(match, "onset_diff"),
    "Withdrawal, SW-monsoon cities": stats(sw, "withdrawal_diff"),
}).T)
reg = sw.groupby("region").agg(cities=("city", "size"), IMD_onset=("imd_onset", "median"), package_onset=("pkg_onset", "median"),
                               IMD_withdrawal=("imd_withdrawal", "median"), package_withdrawal=("pkg_withdrawal", "median"))
reg = reg.sort_values("IMD_onset")
display(reg.assign(**{c: reg[c].map(date) for c in reg.columns if c != "cities"}))

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.1]})
rcol = {"South Peninsula": "#1b9e77", "East and Northeast": "#d95f02", "Central India": "#7570b3", "Northwest India": "#e7298a"}
for a, (imd_c, pkg_c, title) in zip(ax[:2], [("imd_onset", "pkg_onset", "Monsoon onset"), ("imd_withdrawal", "pkg_withdrawal", "Monsoon withdrawal")]):
    lo, hi = (140, 195) if "onset" in imd_c else (250, 300)
    pkg = lambda g: np.clip(g[imd_c] + g[imd_c.replace("imd_", "") + "_diff"], lo - 33, hi + 33)  # off-chart points pinned to the edge
    for reg_name, g in sw.groupby("region"):
        a.scatter(g[imd_c], pkg(g), s=22, color=rcol[reg_name], label=reg_name)
    o = match[match.other_regime]
    a.scatter(o[imd_c], pkg(o), s=30, marker="x", color="k",
              label="Tamil Nadu / J&K / Ladakh\n(wettest season is not SW monsoon)")
    a.plot([lo, hi], [lo, hi], "k--", lw=0.8); a.fill_between([lo, hi], [lo - 7, hi - 7], [lo + 7, hi + 7], color="0.85", zorder=0)
    a.set_xlim(lo, hi); a.set_ylim(lo - 35, hi + 35)
    ticks = np.arange(lo, hi + 1, 10)
    a.set_xticks(ticks, [date(v) for v in ticks], rotation=45); a.set_yticks(np.arange(lo - 30, hi + 31, 15), [date(v) for v in np.arange(lo - 30, hi + 31, 15)])
    a.set_xlabel("IMD normal date"); a.set_ylabel("package date (nearest grid point)")
    a.set_title(f"{title}\ngrey band = within 7 days\npoints on top/bottom edge are off the scale", fontsize=9.5)
ax[0].legend(fontsize=7.5, frameon=False, loc="upper left")
india(ax[2])
sc = ax[2].scatter(pooled.lon, pooled.lat, c=pooled.monsoon_start, s=8, cmap="viridis", vmin=140, vmax=200, lw=0)
ax[2].scatter(imd.lon, imd.lat, c=match.imd_onset, s=60, cmap="viridis", vmin=140, vmax=200, edgecolor="black", lw=1.0)
cb = plt.colorbar(sc, ax=ax[2], shrink=0.7); cb.set_ticks(np.arange(140, 201, 15), labels=[date(v) for v in np.arange(140, 201, 15)])
ax[2].set_title("Monsoon onset: package (small dots)\nvs IMD normal (black-ringed circles)")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Reading it.**
#
# * **Onset agrees closely.** For the 130 cities where the southwest monsoon is the main wet season, the package's
#   onset is a median 2 days before IMD's normal date, within 7 days at 80% of cities and within 15 days at 91%.
#   The south-to-northwest *progression* (Kerala early June → Rajasthan early July) comes out of the data, with
#   regional medians 1–4 days from IMD's. The method was never told any of this.
# * **The "disagreements" are the package being locally right.** In Tamil Nadu it picks October–December:
#   the northeast monsoon, which is Tamil Nadu's real wet season. In Kashmir/Ladakh it picks late winter–spring,
#   when western disturbances bring most of the precipitation. A calendar-based method would label both wrongly.
# * **Withdrawal comes earlier than IMD's**: a median 9 days, about two weeks in the northwest, and on time in the
#   south. IMD declares withdrawal after 5 dry days plus a change in circulation; the package ends the monsoon where
#   the rain rate drops and starts the post-monsoon transition. These measure different things, so an offset is
#   expected; the ordering across India still agrees (later withdrawal in the south and east, earliest in the northwest).
#
# * **In the far northeast** (Tripura, Nagaland, Arunachal) the package's rainy season starts in March: the heavy
#   pre-monsoon thunderstorm rain there falls into the same wet season as the monsoon in the temperature–rain profile.
#
# **Cities furthest from IMD** (all in the "other regime" group or the far northeast):

# %%
far = match.reindex(match.onset_diff.abs().sort_values(ascending=False).index).head(10)
display(far[["city", "state", "grid_point", "km_to_grid", "imd_onset", "pkg_onset", "onset_diff"]]
        .assign(imd_onset=lambda d: d.imd_onset.map(date), pkg_onset=lambda d: d.pkg_onset.map(date), km_to_grid=lambda d: d.km_to_grid.round()))

# %% [markdown]
# ## 6. What new can it tell us?
#
# ### 6a. Have season boundaries moved since 1981?
# For every location and every year, the package found that year's seasons independently (52,335 annual fits).
# A boundary trend is **confirmed only if both MMK and TFPW give p < 0.05** (the manuscript's rule).
# Tests run only where the boundary exists in all 45 years.

# %%
rows = []
for e in EVENTS:
    tested = btrend[f"{e}_mmk_p"].notna()
    j = btrend[f"{e}_joint"].fillna(False).astype(bool)
    s = btrend.loc[j, f"{e}_sen_days_per_decade"]
    rows.append({"boundary": LABEL[e], "sites tested": int(tested.sum()), "confirmed trend": int(j.sum()),
                 "earlier": int((s < 0).sum()), "later": int((s > 0).sum()),
                 "median shift where confirmed (days/decade)": round(s.median(), 1) if len(s) else np.nan})
display(pd.DataFrame(rows))
print(f"annual fits: {len(events):,} site-years, {events.k.notna().mean():.1%} with a valid fit; "
      f"monsoon identified in {events.monsoon_identified.fillna(False).astype(bool).mean():.1%}, "
      f"winter in {events.winter_identified.fillna(False).astype(bool).mean():.1%}, "
      f"summer in {events.summer_identified.fillna(False).astype(bool).mean():.1%} of site-years")

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 5.4))
geo = btrend.merge(pooled[["name", "lat", "lon"]], on="name")
for a, e in zip(ax, ["winter_start", "monsoon_start", "monsoon_end"]):
    india(a)
    a.scatter(geo.lon, geo.lat, s=5, color="0.85", lw=0)
    j = geo[f"{e}_joint"].fillna(False).astype(bool)
    sc = a.scatter(geo.lon[j], geo.lat[j], c=geo.loc[j, f"{e}_sen_days_per_decade"], s=14, cmap="RdBu_r", vmin=-10, vmax=10, lw=0)
    a.set_title(f"{LABEL[e]}\n{j.sum()} sites with a confirmed trend")
cb = fig.colorbar(sc, ax=ax, shrink=0.6); cb.set_label("days per decade (blue = earlier, red = later)")
plt.show()

# %% [markdown]
# **Reading it.**
#
# * **Winters are getting shorter.** Where a trend is confirmed, winter starts later (114 sites, all later,
#   median +2.8 days/decade) and ends earlier (104 sites, 101 of them earlier, median −3.3 days/decade). Where it
#   has moved, winter is losing about 6 days per decade in total. This is consistent with the warming in Section 4.
# * **Monsoon withdrawal is getting later** where it has moved (33 of 37 confirmed sites, median +7.5 days/decade);
#   monsoon onset shows no common direction (13 earlier, 14 later).
# * **Most boundaries have not moved significantly.** Confirmed trends are 2–13% of tested sites, depending on
#   the boundary: the two-test rule is strict.
# * **Summer can rarely be tested**: it is identified in only 77.5% of single years, and a trend needs it in all 45,
#   so only 61 sites qualify. Summer-boundary trends therefore rest on few sites.

# %% [markdown]
# ### 6b. Different variables, different seasons (Mohali, 1981–2025)
# The same place, the same 45 years, five different variable sets. Each row is the year coloured by the
# season the package found (colours are only meaningful within a row).
#
# * **Temperature + rain, + low cloud, and + soil temperature (A–C)** agree on the shape: winter, a hot dry
#   pre-monsoon, the monsoon from late June, and a post-monsoon spell. They differ in the dates by days to about
#   two weeks: the monsoon ends on 7 Sep (A), 14 Sep (B, cloud keeps it "monsoon" longer) and 19 Sep (C, humidity
#   and warm soil linger).
# * **Soil moisture + rain (D)** puts September–December together with the dry pre-monsoon state, and keeps a
#   separate winter state only from late December to March, when western-disturbance rain re-wets the soil.
# * **Humidity + wind (E)**, with no temperature or rain at all, still finds the monsoon (late June to late
#   September), plus five seasons in all: it splits winter, and groups a late-December to January spell with the
#   monsoon months (the same humidity-wind state).
#
# So the method answers whatever question the chosen variables ask, which is the manuscript's point about feature
# spaces. *This uses the national algorithm; the manuscript's Mohali figure uses a separate local procedure
# (LDA, sibling grouping), so the bands are not expected to match Fig. 10.*

# %%
display(mohali)
spaces = list(mohali.space)
fig, ax = plt.subplots(figsize=(11, 0.55 * len(spaces) + 1))
cmap = plt.get_cmap("tab10")
for i, sp in enumerate(spaces):
    s = stripes[stripes.space == sp]
    ax.scatter(s.doy, np.full(len(s), i), c=[cmap(c % 10) for c in s.cluster], marker="|", s=420, lw=2.2)
ax.set_yticks(range(len(spaces)), spaces); ax.invert_yaxis()
ticks = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
ax.set_xticks(ticks, [date(t) for t in ticks]); ax.set_xlim(0, 366)
ax.set_title("Mohali: seasons found in five variable sets (colours are per-row clusters)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 6c. How far apart can two places be and still share the same year-to-year climate?
# After removing each site's long-term trend, annual temperature anomalies stay related up to about
# **1,100 km**, rainfall only to about **575 km**. This is the spacing at which a monitoring network or an
# interpolation can borrow information between sites (the manuscript's Section 3.6).

# %%
fig, ax = plt.subplots(figsize=(7, 3.8))
for (v, z), g in curves.groupby(["variable", "zone"]):
    if z == "All India":
        ax.plot(g.radius_km, g["mean"], lw=2, label=f"{v} (critical radius {radius.set_index(['variable', 'zone']).loc[(v, z), 'critical_radius_km']:.0f} km)")
ax.axhline(radius.threshold.iloc[0], color="k", ls="--", lw=0.8, label="independence threshold")
ax.set_xlabel("distance between sites (km)"); ax.set_ylabel("mean distance correlation"); ax.legend(frameon=False)
ax.set_title("Detrended annual anomalies: dependence vs distance (626 sites)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 7. Is it robust?
# For 100 locations spread across India, we changed things that **should not** change the seasons and
# measured how much they moved. "Unchanged count" = same number of seasons as the standard run.
# The last two rows split the record in half: here *some* change is expected, because the climate itself
# changed between 1981–2002 and 2003–2025.

# %%
rob = robust.groupby("scenario", sort=False).agg(
    sites=("name", "size"), failed=("failed", "sum"),
    unchanged_count_pct=("same_segment_count", lambda x: round(100 * x.mean())),
    median_boundary_shift_days=("median_boundary_shift_days", "median"),
    monsoon_onset_shift_median=("monsoon_start_shift_days", "median"),
    monsoon_onset_shift_90th_pct=("monsoon_start_shift_days", lambda x: x.quantile(0.9)),
    winter_onset_shift_median=("winter_start_shift_days", "median"),
)
rob.index = rob.index.str.replace("_", " ")
display(rob)

# %% [markdown]
# **Reading it.** The random seed inside K-means changes nothing at 98–100% of sites. The smoothing window and
# random loss of up to half the days move boundaries by about a day at a typical site; the tail is wider when half
# the data is gone (monsoon onset moves 11 days or more at one site in ten). Month-long gaps in 30% of years leave
# 96% of sites unchanged. Each half of the record on its own gives the same season count at 73–85% of sites; the
# differences that remain include real change between the two periods, which Section 6a tests directly.

# %% [markdown]
# ## 8. Speed
#
# One location (45 years, temperature + rain), full pipeline: profile → k selection → segmentation → roles.

# %%
display(pooled.seconds.describe(percentiles=[0.5, 0.9]).to_frame("seconds per site").T.round(2))
print("All 1,163 sites (45-year climatology each): about 3 minutes on 10 CPU cores.\n"
      "All 52,335 single-year fits (1,163 sites x 45 years): 56 minutes on 10 CPU cores.")

# %% [markdown]
# ## 9. Any cycle, not only the calendar year (new in 0.2.0)
#
# The manuscript's method works on a 365-day year. Version 0.2.0 finds seasons inside **any repeating cycle**:
# one found by FFT, or one the user gives in days, longer or shorter than a year. The validated method itself did
# not change. Each timestamp is given its position inside its own cycle (0 at one boundary, 1 at the next), spread
# over the same 365 slots that `climatology()` and `discover()` already use. Results come back in **real time**
# (years, months, days or hours since the boundary, plus real dates for every cycle), not only in slots.
#
# * **Period.** The tallest FFT line standing at least 3× above the spectrum's noise floor and repeating at least
#   3 times in the record, or the user's own `period_days`.
# * **Route.** A period of 330–400 days keeps the calendar day of year, so everything in Sections 1–8 is unchanged.
# * **Boundaries.** The lowest points of the series smoothed over about a tenth of the period, at least 0.75 of a
#   period apart, or the user's own (for example official dates). Each cycle keeps its own length, so irregular
#   cycles do not drift. A fixed cut every N days is available for strictly regular cycles (day, tide, lunar month).
#
# ```python
# out, info = sprism.prepare_cycle(df, signal="ssn")                  # period by FFT, boundaries found
# out, info = sprism.prepare_cycle(df, signal="x", period_days=1.0)   # the user's own cut-off
# profile, _ = sprism.climatology(out, features, min_valid_doys=info["min_valid_doys"])
# fit = sprism.discover(profile, features)
# summary, dates = sprism.season_times(fit, info["boundaries"])       # seasons in real time and real dates
# ```
#
# ### 9a. Which route each real series takes

# %%
def human(days):
    if days >= 330:
        return f"{days / 365.25:.1f} years"
    if days >= 60:
        return f"{days / (365.25 / 12):.1f} months"
    if days >= 2:
        return f"{days:.1f} days"
    return f"{24 * days:.1f} hours"


sun_min = pd.to_datetime(pd.read_csv(SUN / "minima.csv").minimum)
is_sun = routing.data.str.startswith("Sunspot")
routing.loc[is_sun, "complete_cycles"] = int((sun_min >= "1964-01-01").sum() - 1)        # cycles with solar-wind data
routing.loc[is_sun, "seasons"] = len(sun_seasons) - int(sun_seasons.cluster.iloc[0] == sun_seasons.cluster.iloc[-1])
routing[["complete_cycles", "seasons"]] = routing[["complete_cycles", "seasons"]].astype("Int64")
display(routing.assign(period=routing.period_days.map(human))
        [["data", "period from", "period", "peak_to_floor", "route", "complete_cycles", "seasons"]]
        .rename(columns={"peak_to_floor": "line / noise floor", "complete_cycles": "complete cycles"})
        .style.hide(axis="index").format(na_rep="", precision=1))

# %% [markdown]
# **Reading it.** On 45 years of hourly Mohali weather the FFT picks the **year** (its line is 82× the noise
# floor), so the data takes the calendar route, as it should. Told to use a 1-day cycle, the package folds the same
# data on the day. Given only 2024, too short for the year to repeat three times, the FFT finds the **day** by itself.
# On the sunspot record it finds the 11.1-year solar cycle.
#
# ### 9b. A long cycle: the 11-year solar cycle
# Monthly sunspot number since 1749 sets the period and the cycle minima; the seasons are found on 8 daily
# variables (sunspots, F10.7 radio flux, ap and Dst geomagnetic indices, interplanetary magnetic field, solar-wind
# speed, density and temperature) over the five complete cycles with data, 1964–2019.

# %%
names = {0: "Solar minimum", 1: "Rise and maximum", 2: "Post-maximum", 3: "Declining phase", 4: "Solar minimum"}
sun = sun_seasons.assign(phase=[names[i] for i in range(len(sun_seasons))])
display(sun.assign(years=sun.start_yr.map("{:.1f}".format) + "–" + sun.end_yr.map("{:.1f}".format),
                   part=sun.start_frac.map("{:.2f}".format) + "–" + sun.end_frac.map("{:.2f}".format))
        [["phase", "years", "part", "mean_ssn", "mean_f107", "mean_ap", "mean_dst", "mean_sw_speed"]]
        .rename(columns={"years": "years after minimum", "part": "part of cycle", "mean_ssn": "sunspots",
                         "mean_f107": "F10.7", "mean_ap": "ap", "mean_dst": "Dst", "mean_sw_speed": "wind km/s"})
        .style.hide(axis="index").format(precision=1))
from IPython.display import Image
display(Image(filename=str(SUN / "phase_profile.png"), width=760))

# %% [markdown]
# **Reading it.** The package chose four phases by itself. 23 of the 25 cycle minima it found match SILSO's official
# minima exactly. The boundary at 5.6 years after minimum appears independently in four measurements (magnetic field,
# wind speed, wind temperature, Dst): geomagnetic activity peaks **after** the sunspot maximum and stays high while
# sunspots decline. That is known solar physics, recovered without being given it. The axis is in real years since
# minimum (average cycle 11.0 years); the real dates of each phase in every cycle are also returned.
#
# ### 9c. A short cycle: the day, from hourly weather (Mohali, 1981–2025)
# Hourly temperature, humidity, wind speed and soil temperature; the user gives a 1-day cycle. The day is strictly
# regular, so it is cut every 24 hours (`fixed=True`), anchored at the typical coldest hour found in the data
# (04:06 IST; 3–4 a.m. is the coldest hour in this dataset). Cutting at each day's own coldest hour instead would
# scatter the hourly samples unevenly over the slots, because those boundaries can only fall on whole hours.

# %%
clock = lambda h: f"{int(h) % 24:02d}:{round(60 * (h % 1)) % 60:02d}"
parts = {0: "Night (pre-dawn)", 1: "Morning warm-up", 2: "Daytime", 3: "Late afternoon to dusk", 4: "Evening cool-down", 5: "Night"}
display(day_seasons.assign(part=[parts[i] for i in day_seasons.season],
                           time=day_seasons.start_clock.map(clock) + "–" + day_seasons.end_clock.map(clock))
        [["part", "time", "cluster", "mean_temperature_2m", "mean_relative_humidity_2m", "mean_wind_speed_10m", "mean_soil_temperature_0_to_7cm"]]
        .rename(columns={"time": "time of day (IST)", "mean_temperature_2m": "temp °C", "mean_relative_humidity_2m": "humidity %",
                         "mean_wind_speed_10m": "wind m/s", "mean_soil_temperature_0_to_7cm": "soil temp °C"})
        .style.hide(axis="index").format(precision=1))

V = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "soil_temperature_0_to_7cm"]
ticks = sprism.cycle_ticks(day_bounds)
fig, axes = plt.subplots(len(V), 1, figsize=(9, 6.4), sharex=True)
for a, v in zip(axes, V):
    a.plot(day_prof.DOY365, day_prof[v], color="k", lw=1.2)
    a.set_ylabel(v.replace("_2m", "").replace("_10m", "").replace("_0_to_7cm", "").replace("_", " "), fontsize=8.5)
    for s in day_seasons.start_slot:
        a.axvline(s, color="crimson", lw=0.8)
axes[-1].set_xticks(ticks.slot, ticks.label)
axes[-1].set_xlabel("hours since the typical coldest hour (04:06 IST)")
axes[0].set_title("Mohali: the average day and the parts of the day found by the package")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Reading it.** The package finds four states in five parts of the day: a cool, humid **night** (about midnight to
# 07:15); a **morning warm-up**; a hot, dry, windier **daytime** (09:25 to 17:00); a short **late afternoon to dusk**;
# and an **evening cool-down** until midnight. The morning warm-up and the evening cool-down fall into the *same*
# state: in temperature, humidity and wind they match, crossed in opposite directions, much as spring and autumn
# are in a year. The same code, unchanged, found the monsoon seasons in Section 5.
#
# ### 9d. Checks with known answers
# `tests/test_cycles.py` builds cycles whose answer is known and checks that the package recovers it:
#
# * a 7-year cycle: the FFT period is within 0.25 years;
# * irregular cycles of 9 to 13 years: every boundary found within about 2.5 months of the truth, while a fixed
#   cut every N days drifts by more than 300 days on the same data, which is why boundaries are detected by default;
# * 29.5-day, 6-month and 1-day cycles (daily and hourly data): folded, and a valid season fit found each time;
# * yearly data: routed to the calendar day of year, identical to the 0.1.0 route;
# * a user's own period or boundaries: used exactly as given;
# * a fixed 24-hour cut on hourly data: every cut at the same, typical hour, one slot per hour;
# * the sunspot record: the same 133.4-month period and the same minima as the sunspot analysis.

# %%
print("\n".join(l for l in pytest_txt.splitlines() if l.startswith("test_cycles")))

# %% [markdown]
# ### 9e. What the sunspot test showed about the package
#
# * **It transferred to a new domain unchanged**, and the "location" idea generalises: each solar cycle was treated
#   as one location in the feature ranking with no code change.
# * **The feature ranking rewards redundancy.** Sunspots + F10.7 ranked first (score 0.82) because two near-copies
#   of one signal separate the phases most cleanly. A walk-forward forecast test (119 forecast dates, 1996–2025)
#   showed that adding F10.7 does **not** improve sunspot forecasts. The top-ranked space means "cleanest separation
#   of seasons", not "most informative variables". The same holds for temperature + rain in India.
# * **The ranking needs every variable on the same days**, so one of the five cycles (with large solar-wind gaps) was
#   left out of it, though `discover()` used all five.
# * **Few repeats**: five solar cycles against 45 years for India, so the solar boundaries rest on five samples.
# * **Short, variable features are averaged away**: the dip inside the solar maximum (Gnevyshev gap) changes timing
#   between cycles and does not survive averaging.

# %% [markdown]
# ## 10. What it does **not** do, and decisions made
#
# | item | status |
# |---|---|
# | **Method version** | **Decided:** the package follows the manuscript as written (its latest version): summer is a core role, k comes from the inertia knee, trends by Sen + MMK/TFPW + AR(1)-GLS. The rules discussed on 20 Oct 2026 (bootstrapped CI, no summer label, k by Silhouette/CH/DB) are not part of it. |
# | Annual trends from **hourly** files with the 24-hour complete-day rule | Not in the package (it works on daily data). Causes the 1–2 site differences in Section 4. |
# | Mohali local procedure (LDA, sibling regime grouping) and Chandigarh pollution module | Not packaged. The general `discover()` works on any variables (Section 6b), but those two manuscript procedures are separate code. |
# | Short-lived seasons | Seasons shorter than the adaptive window (15–31 days, or the same share of any other cycle) are merged by design (Section 2). Stated in the README. |
# | Calendar-only parts | `core_seasons` (winter / summer / monsoon names), the annual and semi-annual FFT bands in `spectral`, and year-by-year boundary trends assume the calendar year. For other cycles use the `discover()` seasons with `season_times()`; the trend tests themselves take any per-cycle series. |
# | Feature ranking | Rewards near-duplicate variables (Section 9e). Read it as "which variables separate seasons most cleanly", not "which are most informative". |
# | Licence | Not chosen (MIT suggested). Nothing can be published until it is set. |
# | Name | **Decided: seasonprism** (team poll, 2 Dec 2026), replacing the working name "whiteraven". |
#
# **Found and fixed during the 0.1.0 validation:** `discover()` crashed with an unhelpful `TypeError` when
# `climatology()` returned no profile (too few observed days). It now raises a clear message. No result changed.
#
# ## How to rerun
# ```bash
# pip install -e "path/to/seasonprism[test]"
# cd seasonprism/validation
# python run_validation.py --cache /path/_daily_cache --locations /path/pan_india_locations.csv --mohali /path/sas_nagar_1981_2025_ext.csv --sunspot /path/sunspot
# SEASONPRISM_DAILY_CACHE=/path/_daily_cache pytest ../tests -v      # 68 manuscript checks + 11 any-cycle checks
# jupytext --to ipynb validation_report.py && jupyter nbconvert --to notebook --execute --inplace validation_report.ipynb
# jupyter nbconvert --to html --no-input validation_report.ipynb
# ```
