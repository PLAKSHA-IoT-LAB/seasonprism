"""Manuscript figure: schematic of the planted-season simulation experiment.

    python make_schematic.py      # writes manuscript/fig_simulation_schematic.{pdf,svg,png}

The example place is drawn with the same generator and settings as the validation run
(run_validation.synthetic_site, clear-seasons scenario, seed 2), and is run through
seasonprism exactly as in synthetic_one; it was not selected for success.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import seasonprism as sprism
from run_validation import SYN_CASES, circ_dist, segment_starts, synthetic_site

OUT = Path(__file__).resolve().parent / "manuscript"
INK, MUTE, RULE, PRU, CAR = "#10131a", "#5a6070", "#c9cdd5", "#0b4f8a", "#c1121f"
TYPE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # validated categorical order
GREYS = ["#e9ebef", "#d3d7de"]
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.edgecolor": MUTE, "axes.linewidth": 0.6,
                     "xtick.color": MUTE, "ytick.color": MUTE, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42})

SEED, N_SEG, N_VARS = 2, 4, 2  # task (seed 2) of the clear-seasons scenario
_, SEP, RAMP, JIT, MISS, YEARS, MIN_LEN = SYN_CASES[0]


def spans(start, end):
    """Circular DOY interval [start, end) as one or two linear spans on 1..366."""
    return [(start, end)] if end <= 366 else [(start, 366), (1, end - 365)]


def season_bands(ax, intervals, colors, labels):
    for (s, e), c, lab in zip(intervals, colors, labels):
        for a, b in spans(s, e):
            ax.axvspan(a, b, color=c, lw=0, zorder=0)
        mid = ((s + e) / 2 - 1) % 365 + 1
        ax.text(mid, 1.02, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=6.5, color=INK, fontweight="bold")


def doy_axis(ax):
    ax.set_xlim(1, 366)
    ax.set_xticks([1, 91, 182, 274, 365])
    ax.set_xlabel("Day of year", fontsize=6.5, color=MUTE, labelpad=1)


def bullets(x, y, lines, width_note=None):
    fig.text(x, y, "\n".join(f"•  {s}" for s in lines), ha="left", va="top", fontsize=6.6,
             color=INK, linespacing=1.45)


# ---------------------------------------------------------------- the example place
df, truth, names = synthetic_site(SEED, N_SEG, SEP, RAMP, JIT, MISS, N_VARS, YEARS, MIN_LEN)
prof, _ = sprism.climatology(df, names)
fit = sprism.discover(prof, names)
found = segment_starts(fit)
errors = [float(circ_dist(t, found).min()) for t in truth]
print(f"k={fit['k']}, found {len(found)} seasons at {found.tolist()}, truth {truth.tolist()}, errors {errors}")

fig = plt.figure(figsize=(7.0, 6.0))
cols = [0.035, 0.365, 0.695]
W, PY, PH = 0.27, 0.715, 0.165
PX, PW = 0.04, 0.23  # plot inset inside a column (room for the y label), plot width
heads = ["1  Build an artificial place", "2  Run seasonprism blind", "3  Score against the planted truth"]
for x, h in zip(cols, heads):
    fig.text(x, 0.965, h, fontsize=8.5, fontweight="bold", color=PRU, ha="left", va="top")
for x in cols[:2]:  # flow arrows between the steps
    fig.add_artist(FancyArrowPatch((x + PX + PW + 0.008, PY + PH / 2), (x + W + 0.03, PY + PH / 2),
                                   transform=fig.transFigure, arrowstyle="-|>", mutation_scale=10,
                                   lw=1.2, color=PRU))

# (a) one simulated year, planted seasons shaded
ax = fig.add_axes([cols[0] + PX, PY, PW, PH])
b = truth.astype(int)
planted = [(b[i], b[i + 1] if i + 1 < len(b) else b[0] + 365) for i in range(len(b))]
season_bands(ax, planted, [GREYS[i % 2] for i in range(len(b))], [f"S{i + 1}" for i in range(len(b))])
year1 = df.iloc[:365]
ax.plot(np.arange(1, 366), year1[names[0]], lw=0.5, color=INK)
doy_axis(ax)
ax.set_ylabel("Variable 1 (noise SD)", fontsize=6.5, color=MUTE, labelpad=1)
ax.set_title("one simulated year, planted seasons S1–S4", fontsize=6.5, color=MUTE, pad=9, loc="left")

# (b) 45-year climatology, discovered seasons coloured by weather type
ax = fig.add_axes([cols[1] + PX, PY, PW, PH])
segs = fit["segments"]
ids = sorted({s["cluster_id"] for s in segs})
letter = {cid: "ABCDE"[i] for i, cid in enumerate(ids)}
for s in segs:
    ax.axvspan(s["start_doy"], s["end_doy"] + 1, color=TYPE_COLORS[ids.index(s["cluster_id"])], alpha=0.28, lw=0, zorder=0)
seen = set()
for s in segs:  # one label per chronological season; the two calendar-edge pieces share one
    key = (s["cluster_id"], s["is_first_linear_segment"] or s["is_last_linear_segment"])
    if key in seen and key[1]:
        continue
    seen.add(key)
    ax.text((s["start_doy"] + s["end_doy"]) / 2, 1.02, letter[s["cluster_id"]], transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=6.5, color=INK, fontweight="bold")
ax.plot(prof.index, prof[names[0]], lw=0.9, color=INK)
for f0 in found:
    ax.axvline(f0, color=INK, lw=0.6, ls=(0, (2, 1.5)))
doy_axis(ax)
ax.set_ylabel("Variable 1, 45-yr mean", fontsize=6.5, color=MUTE, labelpad=1)
ax.set_title(f"found: {len(found)} seasons from k = {fit['k']} weather types", fontsize=6.5, color=MUTE, pad=9, loc="left")

# (c) planted vs found boundaries on the calendar
ax = fig.add_axes([cols[2] + PX, PY, PW, PH])
ax.axhline(0, color=RULE, lw=1.0, zorder=0)
ax.scatter(truth, np.full(len(truth), 0.42), marker="v", s=26, color=INK, zorder=3, label="planted boundary")
ax.scatter(found, np.full(len(found), -0.42), marker="^", s=26, color=CAR, zorder=3, label="found boundary")
for t, e in zip(truth, errors):
    ax.text(t, 0.0, f"{e:.0f} d", ha="center", va="center", fontsize=6, color=INK,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
ax.set_ylim(-1.0, 1.0)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
doy_axis(ax)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=2, frameon=False, fontsize=6,
          handletextpad=0.2, columnspacing=1.0)
ax.set_title("error of each planted boundary", fontsize=6.5, color=MUTE, pad=9, loc="left")

TY = 0.615
bullets(cols[0], TY, [
    "3–6 season boundaries at random days\n    of the year; every season ≥ 40 d",
    "each season gets its own mean in\n    2 or 3 variables, Δ apart (Δ = contrast,\n"
    "    in units of daily-noise SD); neighbours\n    always differ, non-neighbours may repeat",
    "boundaries shift ±3 d each year;\n    seasons blend over 10-d ramps",
    "daily weather: AR(1) noise, φ = 0.6, SD 1",
    "45 years of daily data; 3% of days\n    deleted at random",
])
bullets(cols[1], TY, [
    "365-day climatology (≥ 300 days of year\n    observed; gaps circularly interpolated)",
    "7-d circular smoothing; standardise",
    "K-means for k = 2–8; k from the inertia\n    knee (no default k)",
    "volatility-adaptive window W; runs\n    ≤ W days merged into a neighbour",
    "output: chronological seasons and their\n    boundary days",
    "the true number of seasons is never\n    supplied",
])
bullets(cols[2], TY, [
    "exact count: found seasons = planted\n    seasons?",
    "boundary error: days from each planted\n    boundary to the nearest found one\n    (on the 365-day circle)",
    "share of planted boundaries found\n    within 7 d",
])

# ---------------------------------------------------------------- stress-test scenarios
fig.add_artist(plt.Line2D([0.035, 0.965], [0.36, 0.36], transform=fig.transFigure, color=RULE, lw=0.8))
fig.text(0.035, 0.345, "4  Stress test: 9 scenarios × 40 places = 360 artificial places", fontsize=8.5,
         fontweight="bold", color=PRU, ha="left", va="top")
tiles = [
    ("Clear seasons (baseline)", "Δ = 2 SD; 10-d ramps; ±3 d jitter;\n3% missing; 45 years; seasons ≥ 40 d"),
    ("Weak contrast", "Δ = 0.5 SD"),
    ("Very weak contrast", "Δ = 0.25 SD"),
    ("Near-invisible contrast", "Δ = 0.15 SD"),
    ("Slow transitions", "30-d ramps between seasons"),
    ("Wandering boundaries", "boundaries shift ±10 d each year"),
    ("Gappy record", "40% of days deleted"),
    ("Short record", "only 3 years of data"),
    ("One short season", "one season only 15–25 d long"),
]
tw, th, gx, gy, x0, y0 = 0.296, 0.072, 0.0175, 0.014, 0.035, 0.29
for i, (name, change) in enumerate(tiles):
    r, c = divmod(i, 3)
    x, y = x0 + c * (tw + gx), y0 - r * (th + gy) - th
    base = i == 0
    fig.add_artist(FancyBboxPatch((x, y), tw, th, boxstyle="round,pad=0,rounding_size=0.006",
                                  transform=fig.transFigure, fc="#eef4fa" if base else "white",
                                  ec=PRU if base else RULE, lw=1.0 if base else 0.7))
    fig.text(x + 0.01, y + th - 0.012, name, fontsize=7, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(x + 0.01, y + th - 0.032, change if base else f"changed: {change}", fontsize=6.4, color=INK if base else MUTE,
             ha="left", va="top", linespacing=1.3)
fig.text(0.035, 0.012, "Each scenario: 40 places = 4 season counts (3, 4, 5, 6) × 2 variable counts (2, 3) × 5 random seeds. "
         "Every setting not listed stays at the baseline.", fontsize=6.4, color=MUTE, ha="left", va="bottom")

OUT.mkdir(exist_ok=True)
for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"fig_simulation_schematic.{ext}", dpi=600 if ext == "png" else None, facecolor="white")
print("wrote", OUT)
