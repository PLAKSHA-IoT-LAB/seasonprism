# Pan-India climatology pipeline

This folder holds the full analysis behind the pan-India study. From 45 years (1981–2025)
of hourly ERA5 data at more than a thousand locations, it works out:

- the seasons each place actually has, with their dates, and how those dates are shifting;
- warming and rainfall trends at every location;
- the distance over which places still vary together;
- two case studies: Mohali (hourly weather) and Chandigarh (CPCB air-pollution regimes).

**One command runs everything.** Nine modules run in parallel where they can, each run
gets its own result folder, and failures are logged without stopping the other modules.

> Only want to find seasons in your own data? Use the
> [`seasonprism`](https://pypi.org/project/seasonprism/) package (`pip install seasonprism`).
> For the FFT, ranking, season, trend and spatial steps, it gives the same results as these
> modules, and the test suite checks that.

## Quick start

```bash
cd pipeline
python run_all_pan_india.py --workspace /abs/path/to/workspace --dry-run          # see what will run
python run_all_pan_india.py --workspace /abs/path/to/workspace --max-parallel 4   # run it
```

The dry run prints every resolved path and command, and writes nothing. For the real run,
use `--max-parallel 7` on a large machine or `2` with little RAM. `--workers-per-module 2`
is optional.

**Requirements:** Python 3 with numpy, pandas, scipy, scikit-learn, kneed, dcor,
matplotlib, seaborn, geopandas, shapely, pyproj, joblib, threadpoolctl, imageio and Pillow.

## One folder for inputs and outputs: `--workspace`

`--workspace` is the only required flag. It must be an **absolute path to an existing
folder**, and it is used for both:

- **inputs:** the hourly ERA5 CSVs, location metadata, map boundary, Mohali CSV and CPCB
  files are read from inside it;
- **outputs:** every result, figure and log is written under `new_run/runs/<RUN-ID>/` inside
  it.

There are no separate input and output flags. Pointing `--workspace` somewhere else moves
both. The scripts themselves can live anywhere; keep `run_all_pan_india.py` one level above
`source_modules/`, as it is here.

## Input data (not included)

You provide the data. None of it is in this repository.

```
WORKSPACE/
├── extracted_csvs/                 ERA5 hourly CSV per location
├── sampled_1000_locations.csv      Modules 1, 3, 4, 6
├── pan_india_locations.csv         Module 2 (elevation metadata)
├── india-composite.geojson         Modules 2, 3, 4 (map boundary)
├── sas_nagar_1981_2025_ext.csv     Module 5 (Mohali)
├── chand_poll/                     Module 7 (CPCB sector CSVs)
│   ├── Sector_22_Chandigarh_pollution_2022_2024_cleaned.csv
│   ├── Sector_25_Chandigarh_pollution_2020_2024_cleaned.csv
│   └── Sector_53_Chandigarh_pollution_2022_2024_cleaned.csv
└── new_run/                        created by the launcher (outputs)
```

Module 7 also accepts these file names with a `(1)` or `(2)` suffix, and it rebuilds a missing
365-day CPCB climatology inside its output folder.

## What you get

Every run creates a new `<RUN-ID>` folder and prints its path, so old results are never
overwritten or reused.

```
WORKSPACE/new_run/runs/<RUN-ID>/
├── module_0_fft/                FFT features
├── module_1_feature_ranking/    which variable combinations separate seasons best
├── module_2_elevation/          climate zones vs. topography: maps and tables
├── module_3_seasonal_trends/    seasons, core-season dates (Tables I/II), boundary trends
├── module_4_annual_trends/      annual temperature and rainfall trends, coverage audit
├── module_5_mohali/             Mohali case study
├── module_6_spatial_radius/     how far places vary together (critical radius)
├── module_7_chandigarh/         pollution regimes, diagnostics, GIFs
├── summary_report/              final text summary of the whole run
└── pipeline_logs/               one log per module, plus pipeline_status.json / .txt
```

## Modules

| # | file | what it does |
|---|---|---|
| 0 | `parallel_panindia_fft_features_0.py` | annual and semi-annual FFT features per location |
| 1 | `panindia_feature_space_ranker_1.py` | ranks variable combinations |
| 2 | `plot_panindia_zones_vs_elevation_2.py` | zone clustering vs. elevation |
| 3 | `pan_india_sections_joint_trend_chronological_updated_4.py` | seasons and their trends (Sections 3–4, Table II) |
| 4 | `pan_india_temp_rain_all_available_years_gap_aware_final_3.py` | annual trends (Section 5) |
| 5 | `mohali_daily_aggregate_case_study_section_5.py` | Mohali case study |
| 6 | `spatial_radius_interpol_6.py` | spatial radius |
| 7 | `chand_poll_7.py` | Chandigarh pollution regimes |
| – | `pan_india_summary_report_1981_2025_runlast.py` | summary report, run last |

The numbers at the end of the file names are historical: Module 3's file ends in `_4`, and
Module 4's in `_3`.

## Run order and failures

- Modules 0, 1, 3, 4, 5, 6 and 7 start together.
- Module 2 waits for Module 0's FFT output from the same run.
- The summary waits for Module 3's four Section 3/4 and Table II files. It also waits for
  Module 4, but only to include the optional coverage audit.
- If one module fails, the independent ones carry on and the dependent ones are marked
  SKIPPED; old files are never used in their place. The exit code is then 1 (use
  `--exit-zero` for schedulers that need 0). Details are in `pipeline_logs/`.

## Notes on the method

- The minimum cluster size is 4 in Modules 1, 3, 5 and 7. Module 2 uses fixed-k Ward
  clustering without that guard.
- Modules 4 and 6 each keep their own 90% annual-coverage rule. Module 4 counts only complete
  24-hour days; Module 6's daily builder does not require all 24 hours.
- Module 6's independence threshold is the 95th percentile of distance correlation between
  independent pairs.
- Module 3 can read an existing daily cache at `WORKSPACE/new_run/outputs_1000/_daily_cache`.
  It checks the cache against the input CSV timestamps.
- The launcher only handles file locations, run order and logging. It changes no
  calculation, and it overrides any old input or output environment variables, so a stale
  shell setting cannot redirect a run.
