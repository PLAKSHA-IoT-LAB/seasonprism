"""Solar-cycle 'seasons' with the unchanged seasonality package (seasonprism).

Steps 1-3 now use the package's any-cycle functions (seasonprism.cycles).
1. FFT of the monthly sunspot number (SILSO, 1749-): the dominant period P is the peak that stands
   highest above its local noise floor (mentor's rule), not an assumed 11 years.
2. Minima: lowest points of the 13-month smoothed series, at least 0.75 P apart.
3. Each day gets its position inside its own cycle (0 at one minimum, 1 at the next), spread over
   365 slots -> the package's DOY365 column. The unfinished current cycle is left out.
4. climatology() + discover() exactly as in the manuscript; feature spaces ranked with
   score_feature_spaces() / rank_feature_spaces(), every cycle counted as one 'location'.

Outputs in results/: fft.csv, minima.csv, phase_profile.csv, seasons.csv, feature_ranking.csv, *.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import seasonprism as sprism
from seasonprism.features import rank_feature_spaces, score_feature_spaces

HERE = Path(__file__).parent
RES = HERE / "results"
RES.mkdir(exist_ok=True)
MONTH = 365.25 / 12
VARS = ["ssn", "f107", "ap", "dst", "imf_b", "sw_speed", "sw_dens", "sw_temp"]
def silso_minima():
    """Official cycle-start minima from the SILSO table (sidc.be/SILSO/cyclesminmax); a check only."""
    t = pd.read_csv(HERE / "data/silso_minima.csv")
    return pd.to_datetime(dict(year=t.year, month=t.month, day=1))


def main():
    monthly = pd.read_csv(HERE / "data/monthly.csv", index_col=0, parse_dates=True)
    daily = pd.read_csv(HERE / "data/daily.csv", index_col=0, parse_dates=True)

    # Package route (seasonprism.cycles): FFT period, then minima of the ~period/10 (= 13-month) smoothed series.
    period_days, ratio, fft = sprism.dominant_period(monthly["ssn"])
    period = period_days / MONTH
    fft["period_months"] = fft.pop("period_days") / MONTH
    fft.to_csv(RES / "fft.csv", index=False)
    print(f"dominant period {period:.1f} months = {period / 12:.2f} years, {ratio:.1f}x its noise floor")

    minima, s13 = sprism.find_boundaries(monthly["ssn"], period_days)
    official = silso_minima()
    near = [min(official, key=lambda o: abs(o - m)) for m in minima]
    mins = pd.DataFrame({"minimum": minima, "nearest_silso": near,
                         "diff_months": [round((m - o).days / 30.44, 1) for m, o in zip(minima, near)]})
    mins.to_csv(RES / "minima.csv", index=False)
    print(mins.tail(9).to_string(index=False))

    # Only cycles where OMNI exists for the whole cycle (minima from 1964 on).
    omni_minima = minima[minima >= daily["f107"].first_valid_index()]
    d = daily.copy()
    d["cycle"], d["DOY365"] = sprism.to_cycle_doy365(d.index, omni_minima)
    d = d.dropna(subset=["DOY365"])
    print(f"{d['cycle'].nunique()} complete cycles with OMNI data: {[str(m.date()) for m in omni_minima]}")

    prof, n_obs = sprism.climatology(d, VARS, min_valid_doys=300)
    prof.to_csv(RES / "phase_profile.csv")
    fit = sprism.discover(prof, VARS)
    print(f"discover(): status {fit['status']}, k={fit['k']}, {fit.get('chronological_segment_count')} segments")
    times, dates = sprism.season_times(fit, omni_minima)       # seasons in years since minimum + real dates
    means = pd.DataFrame([{f"mean_{v}": round(s[f"mean_{v}"], 2) for v in VARS} for s in fit.get("segments", [])])
    seasons = pd.concat([times.drop(columns="season"), means], axis=1)
    seasons.to_csv(RES / "seasons.csv", index=False)
    dates.to_csv(RES / "season_dates.csv", index=False)
    print(seasons.to_string(index=False))

    # Feature spaces: each complete cycle is one 'location'.
    scores = []
    for c, g in d.groupby("cycle"):
        p, _ = sprism.climatology(g, VARS, min_valid_doys=300)
        if p is not None:
            scores.append(score_feature_spaces(p, VARS, name=f"cycle_{int(c)}"))
    ranking = rank_feature_spaces(scores)
    ranking.to_csv(RES / "feature_ranking.csv", index=False)
    print(ranking.head(10).to_string(index=False))

    plot(fft, period, monthly, s13, minima, prof, fit, omni_minima)


def plot(fft, period, monthly, s13, minima, prof, fit, cycle_minima):
    f = fft[np.isfinite(fft.period_months) & (fft.period_months <= len(monthly) / 3)]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].loglog(f.period_months / 12, f.amplitude, lw=0.8, label="amplitude")
    ax[0].loglog(f.period_months / 12, f.noise_floor, lw=1.2, label="noise floor (running median)")
    ax[0].axvline(period / 12, color="crimson", ls="--", label=f"dominant period {period / 12:.1f} yr")
    ax[0].set_xlabel("period (years)"); ax[0].set_title("FFT of monthly sunspot number, 1749 onward"); ax[0].legend()
    ax[1].plot(monthly.index, monthly.ssn, lw=0.4, color="grey")
    ax[1].plot(s13.index, s13, color="k")
    for m in minima:
        ax[1].axvline(m, color="crimson", lw=0.6)
    ax[1].set_title("Detected minima (13-month smoothed)"); ax[1].set_ylabel("sunspot number")
    fig.tight_layout(); fig.savefig(RES / "fft_minima.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(len(VARS), 1, figsize=(10, 2 * len(VARS)), sharex=True)
    ticks = sprism.cycle_ticks(cycle_minima)                    # real time (years since minimum)
    for a, v in zip(axes, VARS):
        a.plot(prof.index, prof[v], color="k", lw=1)
        a.set_ylabel(v)
        for s in fit.get("segments", []):
            a.axvline(s["start_doy"], color="crimson", lw=0.8)
    axes[-1].set_xticks(ticks.slot, ticks.label)
    mean_yr = float(np.diff(cycle_minima).mean() / pd.Timedelta(days=365.25))
    axes[-1].set_xlabel(f"years since solar minimum (average cycle, {mean_yr:.1f} yr)")
    top = axes[0].secondary_xaxis("top")
    top.set_xticks([1, 92, 183, 274, 365]); top.set_xlabel("package slot (1-365)")
    axes[0].set_title("Average solar cycle and the seasons discovered by the package", pad=28)
    fig.tight_layout(); fig.savefig(RES / "phase_profile.png", dpi=130); plt.close(fig)

if __name__ == "__main__":
    main()
