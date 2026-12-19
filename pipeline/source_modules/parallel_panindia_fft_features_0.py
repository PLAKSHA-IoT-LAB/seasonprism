#!/usr/bin/env python3
"""MODULE 0 — PAN-INDIA FFT FEATURE EXTRACTION
Purpose: derive annual and semi-annual amplitude/phase descriptors for temperature, dew point and rainfall at each location.
Inputs: per-location hourly ERA5 CSVs; timestamp and variable aliases are resolved from source headers.
Outputs: one combined tab-separated feature table (despite its .csv suffix), one row per location, with 12 amplitude/phase fields plus status/error.
Method: daily median for temperature/dew point; daily sum for precipitation; insert/interpolate missing dates for equally spaced daily FFT; select strongest rFFT bin in 170–195-day and 350–380-day bands.
Execution/dependency: independent raw-data branch; Module 2 consumes the combined TSV. Per-location tasks execute concurrently; parent writes the combined file.

SOURCE MODULE DESCRIPTION
-------------------------
Parallel Pan-India FFT feature extraction for the variable-selection notebook.

OUTPUT CONTRACT
---------------
One combined TSV file; exactly one row per location CSV:
    name
    temp_amplitude_182, temp_phase_182, temp_amplitude_365, temp_phase_365
    dewpoint_amplitude_182, dewpoint_phase_182,
    dewpoint_amplitude_365, dewpoint_phase_365
    rain_amplitude_182, rain_phase_182, rain_amplitude_365, rain_phase_365
    status, error

The notebook joins this file to sampled_1000_locations.csv on `name` and uses
the 12 amplitude/phase columns above. No peak-DOY, period, mean/std, source_file,
or separate status file is written.

SCIENTIFIC CONVENTION (preserved from the supplied generate_fft.py/fft_features.py)
-----------------------------------------------------------------------------------
- Temperature and dew point: daily median.
- Precipitation: daily sum.
- Semi-annual band: 170-195 days.
- Annual band: 350-380 days.
- Amplitude: (2/N) * abs(rFFT coefficient).
- Phase: angle of the selected rFFT coefficient, in radians.
- The strongest FFT bin within each band is selected independently.
- Missing calendar dates are inserted and interpolated before FFT so the samples
  are genuinely one day apart, as required by rfftfreq(d=1).

The feature set is intentionally fixed to Temp + DewPoint + Rain because the
attached variable-selection notebook explicitly uses those three variables.
Actual CSV column names are detected through aliases; arbitrary numeric metadata
columns are NOT treated as measurements.

Parallelism:
- One CSV per task using ThreadPoolExecutor.
- --workers auto detects os.cpu_count(), capped at --max-auto-workers (32 default).
- Every task returns one record; only the parent process writes the combined TSV.
"""

from __future__ import annotations

import argparse
import glob
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

# Actual source-column aliases seen in the supplied extraction scripts/files.
TIME_ALIASES = (
    "timestamp_ist", "time", "timestamp", "datetime", "date"
)
VARIABLE_ALIASES = {
    "temp": (
        "temperature_2m (C)", "temperature_2m_celsius",
        "Temp (C)", "temperature_2m", "temp"
    ),
    "dewpoint": (
        "dew_point_2m (C)", "dew_point_2m_celsius",
        "Dew Point (C)", "dew_point_2m", "dewpoint"
    ),
    "rain": (
        "precipitation (mm)", "precipitation_mm",
        "Rain (mm)", "precipitation", "rain"
    ),
}
FFT_BANDS = {
    "182": (170.0, 195.0),
    "365": (350.0, 380.0),
}
FEATURE_COLUMNS = [
    f"{v}_{kind}_{period}"
    for v in ("temp", "dewpoint", "rain")
    for period in ("182", "365")
    for kind in ("amplitude", "phase")
]
OUTPUT_COLUMNS = ["name"] + FEATURE_COLUMNS + ["status", "error"]


def normalise_header(value) -> str:
    return " ".join(str(value).replace("\ufeff", "").strip().lower().split())


def find_column(columns, aliases):
    """Find a real source column by exact normalized alias, then base-name alias."""
    normalized = {normalise_header(c): c for c in columns}
    for alias in aliases:
        key = normalise_header(alias)
        if key in normalized:
            return normalized[key]

    # Accommodate minor unit suffix differences without matching unrelated fields.
    for alias in aliases:
        base = normalise_header(alias).split(" (")[0]
        if base in normalized:
            return normalized[base]
    return None


def read_source_csv(path: str) -> pd.DataFrame:
    """Read CSV normally; retry after a metadata preamble if timestamp is not in header."""
    df = pd.read_csv(path, low_memory=False)
    if find_column(df.columns, TIME_ALIASES) is not None:
        return df

    header_row = None
    with open(path, "r", encoding="utf-8-sig", errors="replace") as stream:
        for i, line in enumerate(stream):
            low = line.lower()
            if any(token in low for token in ("timestamp_ist", "time,", "datetime")):
                header_row = i
                break
    if header_row is None:
        raise ValueError("Could not identify a timestamp column/header row")
    df = pd.read_csv(path, skiprows=header_row, low_memory=False)
    if find_column(df.columns, TIME_ALIASES) is None:
        raise ValueError(f"No recognised timestamp column; columns={list(df.columns)}")
    return df


def parse_timestamps(series: pd.Series) -> pd.Series:
    """Parse source timestamps without applying any timezone offset."""
    if pd.api.types.is_numeric_dtype(series):
        # Numeric epoch values are parsed as supplied; no IST offset is added/subtracted.
        return pd.to_datetime(series, unit="s", errors="coerce")
    return pd.to_datetime(series, errors="coerce")


def make_daily_series(df: pd.DataFrame, date_col: str, value_col: str,
                      variable: str) -> pd.Series:
    values = pd.to_numeric(df[value_col], errors="coerce")
    work = pd.DataFrame({"date": df[date_col], "value": values}).dropna(subset=["date"])
    grouped = work.groupby("date")["value"]
    if variable == "rain":
        daily = grouped.sum(min_count=1)
    else:
        daily = grouped.median()

    # Insert missing calendar days: FFT assumes equally spaced daily samples.
    daily.index = pd.to_datetime(daily.index).normalize()
    daily = daily.groupby(level=0).mean().sort_index()
    if daily.empty:
        return daily
    complete_index = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(complete_index)
    # Interpolate internal gaps; edge gaps are filled from nearest observed day.
    daily = daily.interpolate(method="time", limit_area="inside").ffill().bfill()
    return daily.astype(float)


def extract_amplitude_phase(daily: pd.Series, variable: str) -> dict:
    """Return only the four amplitude/phase values required by the notebook."""
    result = {}
    if daily.empty or daily.notna().sum() < 400:
        return result

    y = daily.to_numpy(dtype=float)
    if not np.isfinite(y).all() or len(y) < 400:
        return result

    y = y - np.mean(y)
    spectrum = np.fft.rfft(y)
    frequencies = np.fft.rfftfreq(len(y), d=1.0)  # cycles/day
    periods = np.full(frequencies.shape, np.inf, dtype=float)
    nonzero = frequencies > 0
    periods[nonzero] = 1.0 / frequencies[nonzero]
    amplitudes = (2.0 / len(y)) * np.abs(spectrum)
    phases = np.angle(spectrum)

    for period_label, (lower, upper) in FFT_BANDS.items():
        eligible = (periods >= lower) & (periods <= upper)
        if not np.any(eligible):
            continue
        indices = np.flatnonzero(eligible)
        selected = int(indices[np.argmax(amplitudes[eligible])])
        result[f"{variable}_amplitude_{period_label}"] = float(amplitudes[selected])
        result[f"{variable}_phase_{period_label}"] = float(phases[selected])
    return result


def process_location(path: str) -> dict:
    """Read and process one location file; always return exactly one location record."""
    location = Path(path).stem
    record = {column: np.nan for column in FEATURE_COLUMNS}
    record.update({"name": location, "status": "failed", "error": ""})
    try:
        df = read_source_csv(path)
        time_col = find_column(df.columns, TIME_ALIASES)
        if time_col is None:
            raise ValueError("No recognised timestamp column")

        timestamps = parse_timestamps(df[time_col])
        valid = timestamps.notna()
        if not valid.any():
            raise ValueError(f"Timestamp column '{time_col}' has no parseable values")

        df = df.loc[valid].copy()
        # Source timestamps are already IST in this project: do not shift them.
        df["_fft_date"] = timestamps.loc[valid].dt.normalize().to_numpy()

        missing_variables = []
        processed_variables = []
        for variable, aliases in VARIABLE_ALIASES.items():
            value_col = find_column(df.columns, aliases)
            if value_col is None:
                missing_variables.append(variable)
                continue

            daily = make_daily_series(df, "_fft_date", value_col, variable)
            features = extract_amplitude_phase(daily, variable)
            record.update(features)
            expected = [f"{variable}_amplitude_{p}" for p in ("182", "365")] + [
                f"{variable}_phase_{p}" for p in ("182", "365")
            ]
            if all(c in features for c in expected):
                processed_variables.append(variable)
            else:
                missing_variables.append(f"{variable}(insufficient_days_or_frequency_bin)")

        if missing_variables:
            record["status"] = "partial" if processed_variables else "incomplete"
            record["error"] = "Missing/incomplete: " + ", ".join(missing_variables)
        else:
            record["status"] = "ok"
        return record
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record


def main():
    parser = argparse.ArgumentParser(
        description="Parallel FFT extraction: one combined row per location, notebook-compatible."
    )
    parser.add_argument(
        "--data-dir",
        default=os.path.join(os.environ.get("CLIMATOLOGY_WORKSPACE", "/home/administrator/pg_era5_workspace"), "extracted_csvs"),
        help="Directory containing one hourly CSV per location."
    )
    parser.add_argument(
        "--output",
        default=os.path.join(os.environ.get("CLIMATOLOGY_WORKSPACE", "/home/administrator/pg_era5_workspace"), "new_run", "module_0_fft", "fft_features_all_locations.csv"),
        help="Combined output file (tab-separated, as expected by the notebook)."
    )
    parser.add_argument(
        "--workers", default="auto",
        help="'auto' or a positive integer; auto is based on available CPU cores."
    )
    parser.add_argument("--max-auto-workers", type=int, default=32)
    parser.add_argument("--progress-every", type=int, default=25)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.data_dir, "*.csv")))
    if not files:
        raise SystemExit(f"No *.csv files found in: {args.data_dir}")

    cpu_count = os.cpu_count() or 1
    if str(args.workers).lower() == "auto":
        workers = max(1, min(cpu_count, max(1, args.max_auto_workers)))
    else:
        workers = int(args.workers)
        if workers < 1:
            raise SystemExit("--workers must be 'auto' or a positive integer")

    print("=" * 84, flush=True)
    print("PAN-INDIA PARALLEL FFT EXTRACTION", flush=True)
    print(f"Input files       : {len(files)}", flush=True)
    print(f"Input directory   : {args.data_dir}", flush=True)
    print(f"Output table      : {args.output}", flush=True)
    print(f"Detected CPU cores: {cpu_count}", flush=True)
    print(f"Concurrent workers: {workers}", flush=True)
    print("Variables         : temperature + dew point + precipitation", flush=True)
    print("Aggregation       : temperature/dew point = daily median; rain = daily sum", flush=True)
    print("FFT bands         : semi-annual 170-195 d; annual 350-380 d", flush=True)
    print("Output rows       : one per input location CSV", flush=True)
    print("=" * 84, flush=True)

    start = time.time()
    records = []
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_location, path): path for path in files}
        for future in as_completed(futures):
            records.append(future.result())
            completed += 1
            if completed % max(1, args.progress_every) == 0 or completed == len(files):
                elapsed = time.time() - start
                rate = completed / elapsed if elapsed > 0 else 0
                print(
                    f"[Progress] {completed}/{len(files)} locations "
                    f"({completed / len(files):.1%}) | {rate:.2f} locations/s | "
                    f"elapsed {elapsed / 60:.1f} min",
                    flush=True
                )

    output_df = pd.DataFrame(records, columns=OUTPUT_COLUMNS).sort_values("name")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the notebook's existing tab-separated read_csv(..., sep='\\t') contract.
    output_df.to_csv(output_path, sep="\t", index=False, na_rep="")

    status_counts = output_df["status"].value_counts(dropna=False).to_dict()
    print("\n[COMPLETE]", flush=True)
    print(f"Rows written : {len(output_df)}", flush=True)
    print(f"Status counts: {status_counts}", flush=True)
    print(f"Output       : {output_path}", flush=True)
    print(f"Columns      : {len(output_df.columns)} (name + 12 FFT features + status + error)", flush=True)

    # Hard compatibility assertion: the exact fields consumed by notebook cell 1.
    required = set(FEATURE_COLUMNS + ["name"])
    missing = sorted(required - set(output_df.columns))
    if missing:
        raise RuntimeError(f"Notebook compatibility failure; missing columns: {missing}")
    print("[NOTEBOOK CHECK] All required join and clustering columns are present.", flush=True)


if __name__ == "__main__":
    main()