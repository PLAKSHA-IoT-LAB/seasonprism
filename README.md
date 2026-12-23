# seasonprism

Find the seasons in any set of daily measurements (temperature and rainfall, pollution,
river flow, anything with a repeating cycle) without assuming calendar months, a
reference climatology or labelled examples. Then measure how those seasons, and the
yearly values, change over time.

It works on the calendar year and on any other cycle: a day, a lunar month or an
11-year sunspot cycle.

## Install

```bash
pip install seasonprism            # analysis
pip install "seasonprism[plots]"   # plus figures (matplotlib)
```

Python 3.10 or newer.

## Quick start

A self-contained example: ten years of two variables with three seasons planted on
days 1–120, 121–240 and 241–365.

```python
import numpy as np
import pandas as pd
import seasonprism as sprism

t = pd.date_range("2001-01-01", "2010-12-31", freq="D")
doy = sprism.to_365_doy(t).to_numpy()
level = np.select([doy <= 120, doy <= 240], [0.0, 3.0], 1.5)
rng = np.random.default_rng(0)
daily = pd.DataFrame({"time": t,
                      "a": level + rng.normal(0, 0.5, len(t)),
                      "b": -level + rng.normal(0, 0.5, len(t))})

profile, _ = sprism.climatology(daily, ["a", "b"])   # the average year, 365 rows
fit = sprism.discover(profile, ["a", "b"])           # number of seasons and their dates
for s in fit["segments"]:
    print(s["start_doy"], s["end_doy"])
# 1 120
# 121 240
# 241 365
```

## With your own data

The input is a table with a `time` column and one column per variable. Hourly data is
turned into daily first: means by default, sums for the columns you name.

```python
daily = sprism.to_daily(hourly, time_col="time", sum_cols=["precipitation_mm"])
features = ["temperature_2m_celsius", "precipitation_mm"]

profile, n_days = sprism.climatology(daily, features)
fit = sprism.discover(profile, features)     # fit["status"] != "ok" means no clear seasons

# Temperature + rainfall only: name the winter, summer and monsoon segments
# and tag the transitions between them as dry or wet.
roles = sprism.core_seasons(profile, fit, "temperature_2m_celsius", "precipitation_mm")

# Trend of a yearly series (for example, the date a season starts each year).
diag = sprism.analyze_trends(values, years)      # Sen slope, Mann-Kendall variants
gls = sprism.ar1_gls_trend_test(values, years)   # also works when some years are missing
```

How `discover` decides:

1. It smooths the average year over 7 days and scales each variable.
2. It groups the 365 days into 2 to 8 weather types (k-means) and picks the number at the
   point where adding more types stops helping (the "knee" of the inertia curve).
3. It reads the types in date order and merges runs shorter than an adaptive window
   (15–31 days), so each season is a single unbroken block.

If no clear number of types exists, it says so rather than guessing.

## Figures

```python
sprism.plot_steps(daily, profile, fit).savefig("how_it_works.png")  # data, average, types, seasons
sprism.plot_seasons(profile, fit, names={2: "Monsoon"})             # average year, seasons shaded
sprism.plot_stripes({2023: fit_2023, 2024: fit_2024})               # one row of seasons per year
sprism.plot_correlogram({"temperature": curve}, threshold=thr)      # output of sprism.correlogram
```

Each returns a matplotlib Figure. Requires `seasonprism[plots]`.

## Any cycle, not only the calendar year

Every cycle is spread over the same 365 slots, so `climatology` and `discover` work
unchanged. The cycle can be found from the data or given by you. Worked example:
[the seasons of the 11-year solar cycle](https://github.com/PLAKSHA-IoT-LAB/seasonprism/tree/main/examples/sunspot),
with the data and a script to run.

```python
out, info = sprism.prepare_cycle(df, signal="ssn")                   # period found by FFT
out, info = sprism.prepare_cycle(df, signal="x", period_days=29.5)   # your own period in days
out, info = sprism.prepare_cycle(df, signal="ssn", boundaries=minima)  # your own boundaries

profile, _ = sprism.climatology(out, features, min_valid_doys=info["min_valid_doys"])
fit = sprism.discover(profile, features)
summary, dates = sprism.season_times(fit, info["boundaries"])  # seasons in years / days / hours
sprism.plot_seasons(profile, fit, boundaries=info["boundaries"])
```

- **Period:** the strongest FFT peak that stands well above the noise and repeats at least
  three times in the record. A period of 330–400 days is treated as the calendar year.
- **Boundaries:** the low points (or `kind="max"` for high points) of the smoothed series,
  so each cycle keeps its own length. For irregular cycles such as sunspots, these follow
  the data better than a fixed cut.
- **Fixed cut** (`fixed=True`): cuts every `period_days`. Use it for strictly regular
  cycles (day, tide, lunar month).
- **Only complete cycles count.** An unfinished cycle at either end is left out.
- **Settings are in slots.** `smooth_days=7` means 7/365 of a cycle, which is about 2.6
  months for an 11-year cycle.

## Limits

- **Lasting seasons only.** A season shorter than the adaptive window (15–31 days in a
  year, the same share of any other cycle) is merged into its neighbour.
- **Very faint seasons get merged.** When seasons differ by less than the day-to-day noise,
  neighbouring seasons tend to be read as one.
- **Calendar-only parts.** `core_seasons`, the annual and semi-annual bands in `spectral`,
  and year-by-year boundary trends assume the calendar year.
- **Complete rows.** Days with any variable missing are dropped before the average year
  is built.
- **Variable ranking** (`rank_feature_spaces`) scores how cleanly variables separate
  seasons, so near-duplicate variables score high. Choose variables for meaning first.

## What is inside

| module | what it does |
|---|---|
| `seasons` | average year, number of seasons, season dates (any variables) |
| `climate` | winter / summer / monsoon names, dry or wet transitions, circular date helpers |
| `trends` | Sen slope, Mann-Kendall, modified MK (Hamed-Rao), trend-free pre-whitening MK, AR(1)-GLS for series with gaps |
| `features` | ranks variable combinations by how cleanly they separate seasons; Spearman and distance correlation between variables |
| `spatial` | the distance over which sites still vary together (critical radius) |
| `spectral` | strength and timing of the yearly and half-yearly cycles |
| `cycles` | any cycle: period, boundaries, folding onto 365 slots, real-time dates |
| `plots` | figures of the results |

## Reproducing the paper

The original analysis scripts for the pan-India study are in
[`pipeline/`](https://github.com/PLAKSHA-IoT-LAB/seasonprism/tree/main/pipeline) in the
GitHub repository. The test suite checks that seasonprism gives the same results as
those scripts.

```bash
pip install -e ".[test]" && pytest     # from a clone of the repository
```
## Authors & Credits

Developed by research staff and students at Plaksha University:

Lead Architect: Pranoy Ghosh

Student Co-Developer: Sandeep Ram Lekshmanan

Contributors: Research staff, faculty and students at Plaksha University

## Citation

The paper describing the method is in preparation. Until it is out, please cite this
repository: https://github.com/PLAKSHA-IoT-LAB/seasonprism

## Licence

MIT. See [LICENSE](https://github.com/PLAKSHA-IoT-LAB/seasonprism/blob/main/LICENSE).
