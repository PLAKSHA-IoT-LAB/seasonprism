# seasonprism

Find seasons in any multivariate daily series without a calendar, a reference
climatology or prior labels. Then study how those seasons and annual values change.

It packages the methods behind *Dynamic Regional Seasons* (IJOC draft). The functions
are the manuscript modules' code. `tests/test_equivalence.py` checks that they give
the same results as the originals.

```bash
pip install -e path/to/seasonprism          # not on PyPI yet
```

| folder | what is in it |
|---|---|
| `src/seasonprism/` | the package |
| `tests/` | `pytest` suite, including the equivalence checks against `pipeline/` |
| `pipeline/` | the manuscript's original analysis: nine modules and the `run_all_pan_india.py` launcher (see `pipeline/README.txt`) |
| `validation/` | evidence: simulation, IMD comparison, stability, reports (`validation/manuscript/` is the simulation write-up) |

```python
import seasonprism as sprism

daily = sprism.to_daily(hourly, time_col="time", sum_cols=["precipitation_mm"])
profile, n_doys = sprism.climatology(daily, ["temperature_2m_celsius", "precipitation_mm"])

fit = sprism.discover(profile)          # k by inertia knee, adaptive circular segmentation
for s in fit["segments"]:
    print(s["start_doy"], s["end_doy"], s["cluster_id"])

# Optional, for temperature + rainfall only: name the winter, monsoon and summer
# segments and the pre/post-monsoon transitions.
roles = sprism.core_seasons(profile, fit, "temperature_2m_celsius", "precipitation_mm")

# Trend of an annual series. Gaps are allowed for AR(1)-GLS.
diag = sprism.analyze_trends(annual_values, years)        # Sen + MMK + TFPW
gls = sprism.ar1_gls_trend_test(annual_values, years)
```

| module | what it does | manuscript source |
|---|---|---|
| `seasons` | 365-DOY climatology, k by inertia knee, adaptive segmentation (any features) | Module 3, Sections 3–4 |
| `climate` | winter / monsoon / summer roles, pre/post-monsoon wetness, circular DOY helpers | Module 3, Section 4 |
| `features` | ranks variable combinations by Silhouette, Calinski–Harabasz (CH) and Davies–Bouldin (DB); Spearman and distance correlation (dCor) for each variable pair | Module 1 |
| `trends` | Sen slope, Mann–Kendall (MK), modified MK (Hamed–Rao, MMK), trend-free pre-whitening MK (TFPW), gap-aware AR(1)-GLS | Module 4 |
| `spatial` | removes each site's Sen trend, then finds the distance where dCor between sites falls below a null threshold (the critical radius) | Module 6 |
| `spectral` | FFT amplitude and phase of the annual and semi-annual cycles | Module 0 |
| `cycles` | folds any cycle (FFT-detected or given in days, longer or shorter than a year) onto the same 365 slots; real-time ticks and season dates | new in 0.2.0 (sunspot test) |
| `plots` | figures of the results: method steps, average year/cycle with seasons, stripes per year, correlogram (needs `seasonprism[plots]`) | new in 0.2.0 |

## Figures

```bash
pip install -e "path/to/seasonprism[plots]"  # adds matplotlib
```

```python
sprism.plot_steps(daily, profile, fit).savefig("how_it_works.png")   # data, average, weather types, seasons
sprism.plot_seasons(profile, fit, names={2: "Monsoon"})              # average year, seasons shaded and named
sprism.plot_seasons(profile, fit, boundaries=info["boundaries"])     # any cycle: axis in yr / mo / d / h
sprism.plot_stripes({2023: fit_2023, 2024: fit_2024})                # one row of seasons per year
sprism.plot_correlogram({"temperature": curve}, threshold=thr)       # spatial.correlogram output
```

Each returns a matplotlib Figure to save or adjust. They only draw what the analysis
functions return.

## Any cycle, not only the calendar year

The core always works on 365 slots in a `DOY365` column. For the calendar year a slot is
a day of year. For any other cycle, each timestamp gets its position inside its own cycle
(0 at one boundary, 1 at the next), spread over the same 365 slots. `climatology` and
`discover` are unchanged.

```python
out, info = sprism.prepare_cycle(df, signal="ssn")                  # period by FFT, boundaries found
out, info = sprism.prepare_cycle(df, signal="x", period_days=29.5)  # your own cut-off in days
out, info = sprism.prepare_cycle(df, signal="ssn", boundaries=official_minima)  # your own boundaries

profile, _ = sprism.climatology(out, features, min_valid_doys=info["min_valid_doys"])
fit = sprism.discover(profile, features)
summary, dates = sprism.season_times(fit, info["boundaries"])  # seasons in yr / mo / d / h, and real dates
ticks = sprism.cycle_ticks(info["boundaries"])                 # e.g. ax.set_xticks(ticks.slot, ticks.label)
```

- **Period.** `dominant_period`: the tallest FFT line at least 3x above a running-median
  noise floor, seen at least 3 times in the record. A period of 330-400 days keeps the
  calendar route, so daily climate data behaves exactly as before.
- **Boundaries.** `find_boundaries`: minima (or `kind="max"`) of the series smoothed over
  about a tenth of the period, at least 0.75 of a period apart. For sunspots that is the
  13-month SILSO smoothing, and 23 of 25 minima match SILSO's. You can pass your own.
- **Fixed folding** (`fixed=True`, `fixed_boundaries`) cuts every `period_days`. It is right
  for strictly regular cycles (day, tide, lunar month) but drifts on irregular ones: for
  sunspots it puts the 1996 minimum 21 months off. Detected boundaries follow each cycle.
- **Only complete cycles count.** An unfinished cycle has no known length, so its rows get
  no slot.
- **Short cycles** have fewer samples than slots (daily data, 30-day cycle: about 30 per
  cycle). `climatology` fills the gaps by circular interpolation; pass
  `info["min_valid_doys"]`, which scales the usual 300 to the samples per cycle.
- **Settings are in slots.** `smooth_days=7` in `discover` means 7/365 of a cycle (about
  2.6 months for an 11-year cycle).

## Limits to know

- **Persistent seasons only.** A season shorter than the adaptive window (15–31 slots: days in a
  year, the same share of any other cycle) is merged into its neighbour by design.
- **Calendar-only parts.** `core_seasons` (winter / summer / monsoon names), the annual and
  semi-annual bands in `spectral`, and year-by-year boundary trends assume the calendar year. For
  other cycles use the `discover()` seasons with `season_times()`; `analyze_trends` and
  `ar1_gls_trend_test` take any per-cycle series.
- **Feature ranking** scores how cleanly variables separate seasons, so near-duplicate variables
  rank high. It does not measure how informative a variable set is.
- **Complete rows.** Rows with any missing feature are dropped before the profile is built.

**Package report** (plain language: how it works, the evidence, what it finds, other cycles, limits):
`validation/seasonprism_report.html`. The full working behind every number, with code, is the
technical appendix `validation/validation_report.html`. Rebuild both with `run_validation.py`,
`pytest`, then `make_report.py` and the notebook.

## Tests

```bash
pip install -e ".[test]"
pytest                                   # test_equivalence compares against pipeline/source_modules
SEASONPRISM_DAILY_CACHE=path/to/_daily_cache pytest   # also checks real locations
```

## Licence

MIT. See [LICENSE](LICENSE).
