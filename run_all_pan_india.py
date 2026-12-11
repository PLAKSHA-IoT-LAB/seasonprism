#!/usr/bin/env python3
"""Run the nine Pan-India modules from one absolute input/output workspace.

Usage:
  python3 run_all_pan_india.py --workspace /home/administrator/pg_era5_workspace --dry-run
  python3 run_all_pan_india.py --workspace /home/administrator/pg_era5_workspace --max-parallel 4

The workspace root contains INPUT data (extracted_csvs/, location tables,
india-composite.geojson, chand_poll/, Mohali CSV). No source code needs to be
inside the workspace. Every execution writes a *new*, uniquely named directory
WORKSPACE/new_run/runs/<UTC-run-ID>/, with one dedicated output subfolder for
EACH module, a separate summary_report/ folder and pipeline_logs/. All output
paths passed to modules are absolute, with path-dependent environment overrides
set PER SUBPROCESS (not inherited from possibly stale shell settings).

Independent modules 0, 1, 3, 4, 5, 6, 7 execute concurrently. Module 2 starts
only if Module 0 produced a nonempty FFT table in this run. The summary starts
only if canonical Module 3 produced the four required fresh tables; it waits
for Module 4 to finish to include its optional coverage audit when available.
Failures are logged and do not stop unrelated modules. This does not change
any scientific algorithm. For more details see README.txt.

IMPORTANT historical filename crosswalk:
  canonical Module 3 (Sections 3-4/Table II): source filename ends in _4.py;
  canonical Module 4 (Section 5): source filename ends in _3.py.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
JOBS = {
    "fft0": ("Module 0 — FFT", "parallel_panindia_fft_features_0.py", "module_0_fft"),
    "rank1": ("Module 1 — feature-space ranking", "panindia_feature_space_ranker_1.py", "module_1_feature_ranking"),
    "elevation2": ("Module 2 — elevation / FFT comparison", "plot_panindia_zones_vs_elevation_2(1).py", "module_2_elevation"),
    "seasons3": ("Module 3 — Sections 3–4, Table II", "pan_india_sections_joint_trend_chronological_updated_4.py", "module_3_seasonal_trends"),
    "annual4": ("Module 4 — Section 5 annual trends", "pan_india_temp_rain_all_available_years_gap_aware_final_3.py", "module_4_annual_trends"),
    "mohali5": ("Module 5 — Mohali case study", "mohali_daily_aggregate_case_study_section_5.py", "module_5_mohali"),
    "radius6": ("Module 6 — spatial radius", "spatial_radius_interpol_6.py", "module_6_spatial_radius"),
    "chand7": ("Module 7 — Chandigarh pollution", "chand_poll_7.py", "module_7_chandigarh"),
    "report": ("Run-last comprehensive summary", "pan_india_summary_report_1981_2025_runlast (1).py", "summary_report"),
}
INDEPENDENT = ("fft0", "seasons3", "annual4", "rank1", "mohali5", "radius6", "chand7")
REPORT_INPUTS = (
    "table2_temperature_rain_window_trends_1981_2025.csv",
    "table1_actual_core_season_boundary_dates_1981_2025.csv",
    "table2_regional_core_season_boundary_differences_1981_2025.csv",
    "season_boundaries_pan_india_1981_2025.csv",
)
OPTIONAL_AUDIT = "section5_annual_daily_coverage_audit_1981_2025.csv"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fresh_nonempty(path: Path, since: float) -> bool:
    try:
        stats = path.stat()
        return path.is_file() and stats.st_size > 0 and stats.st_mtime >= since - 5
    except OSError:
        return False


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workspace", type=Path, required=True,
                   help="REQUIRED absolute path to input-data workspace and results root")
    p.add_argument("--scripts-dir", type=Path, default=PACKAGE_DIR / "source_modules",
                   help="Optional source-module directory (default: alongside this launcher)")
    p.add_argument("--max-parallel", type=int, default=min(4, max(1, os.cpu_count() or 1)),
                   help="Maximum simultaneous top-level modules (default up to 4)")
    p.add_argument("--workers-per-module", type=int, default=None,
                   help="Worker budget for modules exposing parallelism (default CPUs/max-parallel, capped at 8)")
    p.add_argument("--python", default=sys.executable, help="Python executable (default: current Python)")
    p.add_argument("--dry-run", action="store_true", help="Print exact module commands and input/output directories; do not run")
    p.add_argument("--exit-zero", action="store_true", help="Return 0 even when jobs fail/skip; status report still records them")
    a = p.parse_args()
    if not a.workspace.is_absolute():
        p.error("--workspace must be an ABSOLUTE path, e.g. /home/administrator/pg_era5_workspace")
    if a.max_parallel < 1:
        p.error("--max-parallel must be at least 1")
    if a.workers_per_module is not None and a.workers_per_module < 1:
        p.error("--workers-per-module must be at least 1")
    return a


def main() -> int:
    a = arguments()
    ws = a.workspace.expanduser().resolve()
    scripts = a.scripts_dir.expanduser().resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_id = f"{stamp}_pid{os.getpid()}"
    run_root = ws / "new_run" / "runs" / run_id
    outputs = {key: run_root / folder for key, (_, _, folder) in JOBS.items()}
    logs = run_root / "pipeline_logs"
    fft_path = outputs["fft0"] / "fft_features_all_locations.csv"
    workers = a.workers_per_module or max(1, min(8, (os.cpu_count() or 1) // a.max_parallel))

    # Never inherit input/output overrides from the caller: --workspace is the
    # single source of truth, so changing it redirects ALL inputs and outputs.
    common_env = os.environ.copy()
    common_env.update({
        "CLIMATOLOGY_WORKSPACE": str(ws),
        "CLIMATOLOGY_DAILY_INPUT_DIR": str(ws / "extracted_csvs"),
        "CLIMATOLOGY_DATA_DIR": str(ws / "extracted_csvs"),
        "CLIMATOLOGY_LOCS_CSV": str(ws / "sampled_1000_locations.csv"),
        "CLIMATOLOGY_GEOJSON": str(ws / "india-composite.geojson"),
        "CHAND_DATA_DIR": str(ws / "chand_poll"),
        "CHAND_FALLBACK_DIR": str(ws / "chand_poll"),
        "MOHALI_INPUT_CSV": str(ws / "sas_nagar_1981_2025_ext.csv"),
        "CLIMATE_N_JOBS": str(workers),
        "CLIMATE_TREND_N_JOBS": str(workers),
        "CLIMATE_TABLE2_N_JOBS": str(workers),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
        "MOHALI_SHOW_PLOTS": "0",
        "CLIMATE_SHOW_PLOTS": "0",
        "SPATIAL_SHOW_PLOTS": "0",
        "AUTO_BUILD_YEARLY_MASTER": "1",
        "YEARLY_CSV": str(outputs["radius6"] / "yearly_time_series_1981_2025.csv"),
        "REBUILD_YEARLY_MASTER": "1",
    })
    per_job_env = {key: common_env.copy() for key in JOBS}
    per_job_env["seasons3"].update({
        "CLIMATE_OUTPUT_DIR": str(outputs["seasons3"]),
        "MODULE3_AUX_OUTPUT_DIR": str(outputs["seasons3"] / "auxiliary"),
    })
    per_job_env["annual4"].update({
        "CLIMATE_OUTPUT_DIR": str(outputs["annual4"]),
    })
    per_job_env["mohali5"].update({
        "MOHALI_OUTPUT_DIR": str(outputs["mohali5"]),
        "MOHALI_AUX_OUTPUT_DIR": str(outputs["mohali5"] / "auxiliary"),
    })
    per_job_env["radius6"].update({
        "SPATIAL_RADIUS_OUT": str(outputs["radius6"]),
    })
    per_job_env["chand7"].update({
        "CHAND_OUTPUT_DIR": str(outputs["chand7"]),
    })
    # Reader for Module 3's legacy precomputed cache. It is read-only and
    # source mtime-checked; all newly created outputs stay in this run tree.
    per_job_env["seasons3"]["CLIMATE_DAILY_CACHE_DIR"] = str(ws / "new_run" / "outputs_1000" / "_daily_cache")

    commands = {
        "fft0": [a.python, str(scripts / JOBS["fft0"][1]),
                 "--data-dir", str(ws / "extracted_csvs"),
                 "--output", str(fft_path), "--workers", str(workers)],
        "rank1": [a.python, str(scripts / JOBS["rank1"][1]),
                  "--data-dir", str(ws / "extracted_csvs"),
                  "--locations", str(ws / "sampled_1000_locations.csv"),
                  "--output", str(outputs["rank1"] / "panindia_feature_spaces_ranked.csv"),
                  "--min-cluster-size", "4", "--workers", str(workers)],
        "elevation2": [a.python, str(scripts / JOBS["elevation2"][1]),
                       "--fft-file", str(fft_path),
                       "--metadata", str(ws / "pan_india_locations.csv"),
                       "--geojson", str(ws / "india-composite.geojson"),
                       "--out-dir", str(outputs["elevation2"])],
        "seasons3": [a.python, str(scripts / JOBS["seasons3"][1])],
        "annual4": [a.python, str(scripts / JOBS["annual4"][1])],
        "mohali5": [a.python, str(scripts / JOBS["mohali5"][1])],
        "radius6": [a.python, str(scripts / JOBS["radius6"][1])],
        "chand7": [a.python, str(scripts / JOBS["chand7"][1])],
        "report": [a.python, str(scripts / JOBS["report"][1]),
                   "--output-dir", str(outputs["report"] / "inputs_current_run"),
                   "--output-file", str(outputs["report"] / "pan_india_comprehensive_summary_1981_2025.txt")],
    }

    print(f"Workspace INPUT root: {ws}", flush=True)
    print(f"Run OUTPUT root:      {run_root}", flush=True)
    print(f"Python source modules: {scripts}", flush=True)
    print(f"Parallel modules: {a.max_parallel}; worker budget per module: {workers}", flush=True)
    for key in (*INDEPENDENT, "elevation2", "report"):
        print(f"  {key:10} OUTPUT {outputs[key]}", flush=True)
        print(f"             CMD    {shlex.join(commands[key])}", flush=True)
    if a.dry_run:
        print("DRY RUN: no files or folders were written; no analysis executed.")
        return 0
    if not ws.is_dir():
        print(f"ERROR: workspace does not exist: {ws}", file=sys.stderr)
        return 2
    if not scripts.is_dir():
        print(f"ERROR: source_modules directory does not exist: {scripts}", file=sys.stderr)
        return 2
    logs.mkdir(parents=True, exist_ok=True)
    started = time.time()
    # Each run has distinct output folders; don't reuse old summary/FFT tables.
    stage = outputs["report"] / "inputs_current_run"
    status: dict[str, dict] = {}
    pending = list(INDEPENDENT)
    active = {}

    def skip(key: str, why: str) -> None:
        status[key] = {
            "label": JOBS[key][0], "source": JOBS[key][1], "output_dir": str(outputs[key]),
            "state": "skipped", "reason": why, "finished_utc": now_utc(),
        }
        print(f"[SKIPPED] {key}: {why}", flush=True)

    def unlock() -> None:
        active_keys = set(active.values())
        if "fft0" in status and "elevation2" not in status and "elevation2" not in pending and "elevation2" not in active_keys:
            if status["fft0"]["state"] != "ok":
                skip("elevation2", "Module 0 failed; old FFT outputs will never be used")
            elif not fresh_nonempty(fft_path, started):
                skip("elevation2", f"Module 0 did not produce a fresh nonempty FFT table: {fft_path}")
            else:
                pending.insert(0, "elevation2")
        if ("seasons3" in status and "annual4" in status and "report" not in status
                and "report" not in pending and "report" not in active_keys):
            if status["seasons3"]["state"] != "ok":
                skip("report", "Required canonical Module 3 failed")
                return
            missing = [n for n in REPORT_INPUTS if not fresh_nonempty(outputs["seasons3"] / n, started)]
            if missing:
                skip("report", "Missing current-run Module 3 table(s): " + ", ".join(missing))
                return
            try:
                stage.mkdir(parents=True, exist_ok=True)
                for n in REPORT_INPUTS:
                    src, dst = outputs["seasons3"] / n, stage / n
                    try:
                        dst.symlink_to(src)
                    except OSError:
                        shutil.copy2(src, dst)
                optional = outputs["annual4"] / OPTIONAL_AUDIT
                if status["annual4"]["state"] == "ok" and fresh_nonempty(optional, started):
                    dst = stage / OPTIONAL_AUDIT
                    try:
                        dst.symlink_to(optional)
                    except OSError:
                        shutil.copy2(optional, dst)
                pending.insert(0, "report")
            except OSError as e:
                skip("report", f"Cannot stage current-run report tables: {e}")

    def run_job(key: str) -> dict:
        command = commands[key]
        logfile = logs / f"{key}.log"
        begin = time.time()
        record: dict = {
            "label": JOBS[key][0], "source": JOBS[key][1], "command": command,
            "input_workspace": str(ws), "output_dir": str(outputs[key]),
            "log_file": str(logfile), "started_utc": now_utc(),
        }
        with logfile.open("w", encoding="utf-8") as stream:
            stream.write(f"Started: {now_utc()}\nCommand: {shlex.join(command)}\n")
            stream.write(f"Workspace (cwd): {ws}\nOutput folder: {outputs[key]}\n\n")
            stream.flush()
            try:
                script_file = scripts / JOBS[key][1]
                if not script_file.is_file():
                    raise FileNotFoundError(f"Missing Python module: {script_file}")
                # cwd=ws also controls any script-relative input lookups.
                process = subprocess.run(command, cwd=ws, env=per_job_env[key],
                                         stdout=stream, stderr=subprocess.STDOUT, check=False)
                record["return_code"] = process.returncode
                record["state"] = "ok" if process.returncode == 0 else "failed"
                if process.returncode:
                    record["reason"] = f"Python returned {process.returncode}"
            except Exception as e:
                record.update(state="failed", reason=f"{type(e).__name__}: {e}")
                stream.write(f"\nLAUNCHER EXCEPTION: {record['reason']}\n")
            finally:
                record["finished_utc"] = now_utc()
                record["seconds"] = round(time.time() - begin, 2)
                stream.write(f"\nFinal status: {record['state']}\n")
        return record

    print("Executing independent modules concurrently. Module 2/report unlock upon dependencies.", flush=True)
    with ThreadPoolExecutor(max_workers=a.max_parallel) as pool:
        while len(status) < len(JOBS):
            unlock()
            while pending and len(active) < a.max_parallel:
                key = pending.pop(0)
                print(f"[START] {key} — {JOBS[key][0]}", flush=True)
                active[pool.submit(run_job, key)] = key
            if not active:
                if not pending:
                    break
                continue
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                key = active.pop(future)
                try:
                    record = future.result()
                except Exception as e:
                    record = {"label": JOBS[key][0], "source": JOBS[key][1],
                              "output_dir": str(outputs[key]), "state": "failed",
                              "reason": f"Unexpected launcher error: {e}", "finished_utc": now_utc()}
                status[key] = record
                print(f"[{record['state'].upper()}] {key}"
                      + (f" — {record['reason']}" if record.get("reason") else ""), flush=True)
        unlock()
    for key in JOBS:
        if key not in status:
            skip(key, "Dependency not satisfied / launcher could not schedule this job")

    counts = {state: sum(1 for r in status.values() if r["state"] == state)
              for state in ("ok", "failed", "skipped")}
    report = {
        "run_id": run_id, "workspace": str(ws), "output_root": str(run_root),
        "scripts_dir": str(scripts), "logs_dir": str(logs),
        "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(timespec="seconds"),
        "finished_utc": now_utc(), "max_parallel": a.max_parallel,
        "workers_per_module": workers, "counts": counts,
        "tasks": {key: status[key] for key in JOBS},
    }
    status_json = logs / "pipeline_status.json"
    status_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (logs / "pipeline_status.txt").write_text(
        f"Pan-India results: {run_root}\nWorkspace inputs: {ws}\n"
        + "\n".join(f"{key:11} {status[key]['state']:8} {status[key]['output_dir']}"
                    + (f" — {status[key].get('reason')}" if status[key].get("reason") else "") for key in JOBS)
        + f"\n\nCounts: {counts}\nLogs: {logs}\n", encoding="utf-8")
    print(f"\nPipeline finished: {counts}\nOutput root: {run_root}\nStatus: {status_json}", flush=True)
    return 0 if a.exit_zero or not (counts["failed"] or counts["skipped"]) else 1


if __name__ == "__main__":
    sys.exit(main())
