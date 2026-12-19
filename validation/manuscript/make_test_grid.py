"""12 planted-season tests from our own simulation (simulate_planted_seasons.py), drawn like the
mentor's 12-test figure: 3/4/5/6 planted seasons x 3 scenarios, both variables, planted vs found.
Each panel is the FIRST 2-variable place of that cell in the real 360-place run (no picking);
the title also gives how many of the cell's 10 places were found exactly."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import seasonprism as sprism
from simulate_planted_seasons import SEASONS_X_VARS, SYN_CASES, circ_dist, segment_starts, synthetic_site

INK, CAR, MUTE = "#10131a", "#c1121f", "#5a6070"
COLS = ["#257de0", "#f47230"]
SHOW = ["clear seasons", "only 3 years of data", "weak contrast (0.5 sd)"]
res = pd.read_csv("../results/synthetic_recovery.csv")
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(4, 3, figsize=(10, 8.4), sharex=True)
for c, label in enumerate(SHOW):
    ci = [x[0] for x in SYN_CASES].index(label)
    _, sep, ramp, jit, miss, years, min_len = SYN_CASES[ci]
    for r, n in enumerate((3, 4, 5, 6)):
        s = SEASONS_X_VARS.index((n, 2))  # first 2-variable place of this cell
        seed = 1000 * ci + s
        df, truth, names = synthetic_site(seed, n, sep, ramp, jit, miss, 2, years, min_len)
        prof, _ = sprism.climatology(df, names)
        fit = sprism.discover(prof, names)
        found = segment_starts(fit)
        row = res[(res.seed == seed) & (res.case == label)].iloc[0]
        assert row.found_seasons == len(found)  # same result as the published run
        cell = res[(res.case == label) & (res.true_seasons == n)]
        ax = axes[r, c]
        for j, v in enumerate(names):
            ax.plot(prof.index, prof[v], color=COLS[j], lw=0.9)
        for b in truth:
            ax.axvline(b, color=INK, lw=1.8, alpha=0.3)
        for b in found:
            ax.axvline(b, color=CAR, lw=0.8, ls=(0, (3, 2)))
        err = max(circ_dist(t, found).min() for t in truth)
        ax.set_title(f"{n} planted: found {len(found)}  (worst break off by {err:.0f} d)\n"
                     f"this cell: {int((cell.found_seasons == n).sum())}/10 places exact",
                     fontsize=7, loc="left", color=INK)
        ax.set_xlim(1, 365)
        if r == 0:
            ax.text(0.0, 1.42, label if "years" in label else f"{label}, {years} years", transform=ax.transAxes, fontsize=8, weight="bold", color=INK)
        if r == 3:
            ax.set_xlabel("day of year", color=MUTE)
        if c == 0:
            ax.set_ylabel("value (daily-noise SD units)", color=MUTE)
for j, col in enumerate(COLS):
    axes[0, 2].text(1.0, 1.42 - 0.13 * j, f"var{j}", transform=axes[0, 2].transAxes, ha="right", color=col, weight="bold")
fig.text(0.01, 0.005, "Seasons found from both variables together (one fit per place).   grey = planted boundary   "
         "red dashed = found boundary   lines = the average year seasonprism sees", fontsize=6.5, color=MUTE)
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig("fig_planted_vs_found_grid.png", dpi=200)
