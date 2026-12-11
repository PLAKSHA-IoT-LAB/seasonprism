PAN-INDIA CLIMATOLOGY — SINGLE-WORKSPACE RUNNER (14 NOVEMBER 2026)
===================================================================

This ZIP is deliberately minimal: nine final Python modules, ONE master
starter (run_all_pan_india.py) and this README.txt. The scientific algorithms
and established thresholds remain unchanged. The changes are for input/output
path handling, orchestration, and logging.

THE MOST IMPORTANT POINT: WHAT --workspace DOES
------------------------------------------------
--workspace is ONE REQUIRED ABSOLUTE DIRECTORY, used for BOTH:
  (A) INPUTS:  Read hourly ERA5 CSVs, location metadata, map boundaries,
               Mohali CSV and CPCB source files from inside that directory.
  (B) OUTPUTS: Write ALL module results, intermediate products, figures and
               launcher logs under that directory's new_run/runs/ tree.

You do NOT specify separate input and output flags. For example,

  --workspace /home/administrator/pg_era5_workspace

means the input ERA5 files are read from:
  /home/administrator/pg_era5_workspace/extracted_csvs/

and ALL new results go inside a unique run-specific folder such as:
  /home/administrator/pg_era5_workspace/new_run/runs/20261114T150000_000000Z_pid12345/

Each module has ITS OWN subfolder within that run. Changing --workspace
redirects inputs AND all generated results to the new root. No source Python
script needs to be moved into the workspace.

WHERE TO EXTRACT THE ZIP
------------------------
Extract it as one directory. Keep the launcher ONE LEVEL ABOVE source_modules/:

  /home/administrator/climate_scripts/
      run_all_pan_india.py
      README.txt
      source_modules/
          parallel_panindia_fft_features_0.py
          panindia_feature_space_ranker_1.py
          plot_panindia_zones_vs_elevation_2(1).py
          pan_india_sections_joint_trend_chronological_updated_4.py
          pan_india_temp_rain_all_available_years_gap_aware_final_3.py
          mohali_daily_aggregate_case_study_section_5.py
          spatial_radius_interpol_6.py
          chand_poll_7.py
          pan_india_summary_report_1981_2025_runlast (1).py

The package may be located inside or outside the workspace.

EXPECTED DATA LAYOUT (YOU PROVIDE THE INPUT DATA)
-------------------------------------------------
  /home/administrator/pg_era5_workspace/
      extracted_csvs/                         ERA5 per-location hourly CSVs
      sampled_1000_locations.csv              Modules 1, 3, 4 and 6
      pan_india_locations.csv                 Module 2 elevation metadata
      india-composite.geojson                 Modules 2, 3 and 4 map boundary
      sas_nagar_1981_2025_ext.csv             Module 5 Mohali input
      chand_poll/                             Module 7 raw sector input CSVs
          Sector_22_Chandigarh_pollution_2022_2024_cleaned.csv
          Sector_25_Chandigarh_pollution_2020_2024_cleaned.csv
          Sector_53_Chandigarh_pollution_2022_2024_cleaned.csv
      new_run/                                CREATED BY LAUNCHER; outputs

For Module 7 the source also accepts filenames with '(1)' or '(2)' suffixes;
it rebuilds a missing 365-day CPCB climatology inside its output folder. All
source CSVs must be genuine input data: none are included in this ZIP.

TWO COMMANDS (RUN FROM THE DIRECTORY HOLDING run_all_pan_india.py)
------------------------------------------------------------------
1. DRY RUN — show all absolute resolved output paths and executable commands:

  python3 run_all_pan_india.py --workspace /home/administrator/pg_era5_workspace --dry-run

   Dry run writes nothing and does not run the scientific analyses.

2. REAL RUN — execute the independent branches simultaneously:

  python3 run_all_pan_india.py --workspace /home/administrator/pg_era5_workspace --max-parallel 4

For machines with enough RAM/CPU, increase --max-parallel to 7. With less RAM,
use 2. The runner assigns a worker budget to individual modules to reduce
oversubscription. Optional: --workers-per-module 2. An actual Python
environment with required third-party packages (pandas, geopandas, sklearn,
matplotlib, etc.) and source input data is necessary.

EXAMPLE WHEN SCRIPT LOCATION DIFFERS FROM WORKSPACE
---------------------------------------------------
  cd /home/administrator/climate_scripts
  python3 run_all_pan_india.py --workspace /data2/climate_project --max-parallel 4

Now inputs must exist under /data2/climate_project/, and new results appear
under /data2/climate_project/new_run/runs/<RUN-ID>/.

RESULT FOLDER LAYOUT — GUARANTEED PER-RUN ISOLATION
---------------------------------------------------
  WORKSPACE/new_run/runs/<RUN-ID>/
      module_0_fft/                 FFT features (TSV with .csv suffix)
      module_1_feature_ranking/     Feature-space ranking and correlations
      module_2_elevation/          Elevation/FFT clustering maps and tables
      module_3_seasonal_trends/    Sections 3-4, Table I/II and other outputs
          _per_location/          Per-location intermediate JSON files
          auxiliary/              Module-specific auxiliary output folder
      module_4_annual_trends/      Section 5 annual trends and coverage audit
      module_5_mohali/             Mohali tables, figures and intermediates
          auxiliary/
      module_6_spatial_radius/     Annual master, coverage and radius analyses
      module_7_chandigarh/         CPCB climatology, coverage, diagnostics, GIFs
          sectorwise_pollution_regime_outputs/
      summary_report/             Final report and staged current-run input CSVs
      pipeline_logs/              One .log per task, pipeline_status.json/.txt

Every invocation creates a NEW <RUN-ID>. The launcher prints its full result
path on screen. Old run directories are not overwritten or reused for
Module 0 -> Module 2 or Module 3/4 -> summary dependencies.

DEPENDENCY ORDER, PARALLEL EXECUTION, FAILURE HANDLING
------------------------------------------------------
* Independent jobs: Modules 0, 1, 3, 4, 5, 6, 7 may start concurrently.
* Module 2 starts AFTER Module 0 succeeds and produces its current-run FFT TSV.
* The summary starts AFTER canonical Module 3 succeeds and creates the four
  fresh, required Section 3/4 and Table II files. It waits for canonical
  Module 4 only to include a fresh optional Section 5 coverage audit.
* Independent jobs continue if a different module fails. Dependent jobs are
  marked SKIPPED rather than using old files. Return code 1 means one or more
  modules failed/skipped, after the others finished; see pipeline_status.json.
  The optional --exit-zero is for schedulers requiring exit code zero.
* Errors, full commands, start/end time, return codes, and paths are captured
  in pipeline_logs/ for each unique run.

CANONICAL MODULE NUMBERING (SOURCE FILENAMES WERE RETAINED)
-----------------------------------------------------------
Module 0: parallel_panindia_fft_features_0.py
Module 1: panindia_feature_space_ranker_1.py
Module 2: plot_panindia_zones_vs_elevation_2(1).py
Module 3: pan_india_sections_joint_trend_chronological_updated_4.py
          Sections 3-4 and Table II, despite legacy filename suffix '_4'.
Module 4: pan_india_temp_rain_all_available_years_gap_aware_final_3.py
          Section 5 annual temperatures/rainfall, despite suffix '_3'.
Module 5: mohali_daily_aggregate_case_study_section_5.py
Module 6: spatial_radius_interpol_6.py
Module 7: chand_poll_7.py
Final:    pan_india_summary_report_1981_2025_runlast (1).py

SCIENTIFIC CONSISTENCY NOTES
----------------------------
Module 1 minimum cluster size remains 4, as do the guards in Modules 3, 5,
and 7. Module 2 uses fixed-k Ward clustering without that guard. Module 4 and
Module 6 keep their own 90% annual coverage criteria. Module 4 counts only
complete 24-hour days; Module 6's daily aggregate builder does not enforce
all 24 hourly bins. Module 6's 95th-percentile dCor independence null is
unchanged. No numerical results were recomputed in preparing this package.

PORTABILITY / CAVEATS
---------------------
--workspace MUST be an absolute path and its directory MUST already exist.
The launcher overrides relevant input/output environment variables so that
an old shell setting cannot redirect your run. It passes absolute output
paths to modules via existing CLI parameters or module-specific environment
variables. All modified path logic concerns file locations, not mathematical
calculations. Module 3 can READ the optional pre-existing DAILY cache at
WORKSPACE/new_run/outputs_1000/_daily_cache; it checks cache timestamps against
input CSVs, and all newly generated outputs stay inside the run's folder.

The runner was syntax-checked and tested with lightweight mock scientific
modules for scheduling and failure handling; the full analysis could not be
run without your ERA5, location, boundary and CPCB input datasets.
