# -*- coding: utf-8 -*-
"""Standalone Pan-India results-summary writer (1981–2025).

FINAL REPORT MODULE — PAN-INDIA MANUSCRIPT SUMMARY
Purpose: assemble the final text summary from already-produced Section 3–4 and Table-II outputs.
Inputs: Table-II rolling-window trend CSV, Table-I core boundary dates, regional boundary differences, pooled season-boundary CSV; optional canonical Module 4 annual coverage audit.
Outputs: pan_india_comprehensive_summary_1981_2025.txt.
Method: reporting only; does not refit K-means, Kneedle, chronological segmentation, annual boundaries or trend tests. Preserves the distinct Table-II joint MMK+TFPW significance gate and circular boundary summaries. The optional annual audit is described using the adopted >=90% annual complete-day acceptance rule; it does not modify Table-II eligibility.
Execution/dependency: run after canonical Module 3's required result CSVs; canonical Module 4's annual coverage audit is optional. This is the final report-writing stage.

PURPOSE
-------
Create one sequential TXT report matching the five supplied example panels:
  1. Key rolling-10-year climate-trend findings.
  2. Full trend-direction counts across the Table-II metrics.
  3. Median Sen-slope magnitudes for qualifying locations.
  4. Actual pooled seasonal/transition boundary dates across India.
  5. Regional differences in monsoon timing and pre-monsoon identification.

DESIGN: REUSE UPSTREAM ANALYSIS; DO NOT RE-FIT CLIMATE MODELS
------------------------------------------------------------
This is a reporting stage, not a second climatology implementation. It reads the
CSV outputs produced by the existing standalone Sections 3–4 and Table II module (canonical Module 3). It does not
recalculate K-Means, Kneedle, chronological segments, annual boundaries, or MK
statistics. In particular, the rolling-window trend counts and Sen slopes are
read from `table2_temperature_rain_window_trends_1981_2025.csv`, which is produced
by the existing Table-II helper and its shared Section-0 `analyze_trends()`.

For the eight boundary dates, six core boundaries are taken directly from the
existing Table 1 CSV. The four transition boundaries (pre-/post-monsoon onset /
withdrawal) are summarised from the existing pooled Section-4 climatology CSV.
Their date median and circular departures use exact copies of the Section-4
`_s4_circular_median`, `_s4_wrap_diff`, and `_s4_doy_label` definitions. Region
labels use the exact Section-4 `_s4_region` coordinate rules.

UPSTREAM RULES THAT THIS REPORT PRESERVES
-----------------------------------------
- Table-II trend results concern the overlapping 10-year windows (step=1), not
  the separate Section-5 annual 1981–2025 trend test.
- A Table-II trend is qualifying only when BOTH Hamed–Rao MMK and Yue–Wang
  TFPW-MK p-values are < 0.05. The upstream Sen slope is reported only after
  this joint gate. This script reads those upstream decisions; it does not
  substitute the separate-test Section-5 rule or the gap-aware AR(1)-GLS test.
- The Table-II annual helper keeps literal DOY 1..365, retains February 29 at
  DOY 60, excludes only DOY 366, requires all 365 daily bins for a year, and
  does not impute missing bins or rescale rainfall. Ten-year windows are emitted
  only when all ten consecutive annual values are present.
- The 10-year windows overlap by nine years, so their trend points are dependent
  by construction. The report describes trends in the window statistics.
- Section-4 pooled boundaries come from the existing dynamically segmented
  temperature + rainfall profile. Pre-/post-monsoon are adjacent transition
  segments, not extra core-season labels. Reported dates are location-derived
  medians, not fixed calendar definitions or official IMD dates.
- Counts are numbers of locations, not percentages of India's land area.

INPUT CSVs (all expected in CLIMATE_OUTPUT_DIR)
------------------------------------------------
Required:
  table2_temperature_rain_window_trends_1981_2025.csv
  table1_actual_core_season_boundary_dates_1981_2025.csv
  table2_regional_core_season_boundary_differences_1981_2025.csv
  season_boundaries_pan_india_1981_2025.csv

Optional:
  section5_annual_daily_coverage_audit_1981_2025.csv
  If present, the separate Section-5 annual-coverage cohort is appended as a
  clearly distinguished note. It is not used to alter Table-II eligibility.

Run after the upstream Sections 3–4 / Table-II outputs have been generated:
  python pan_india_summary_report_1981_2025.py

Override paths with CLIMATE_OUTPUT_DIR, CLIMATOLOGY_WORKSPACE, or --output-dir.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

START_YEAR = 1981
END_YEAR = 2025
ALPHA = 0.05
MEDIAN_DEPARTURE_DAYS = 30

WORKSPACE = Path(os.environ.get("CLIMATOLOGY_WORKSPACE", "/home/administrator/pg_era5_workspace"))
DEFAULT_OUT = Path(os.environ.get("CLIMATE_OUTPUT_DIR", str(WORKSPACE / "new_run" / "output_regimes")))
REPORT_NAME = "pan_india_comprehensive_summary_1981_2025.txt"

TREND_FILE = "table2_temperature_rain_window_trends_1981_2025.csv"
CORE_BOUNDARY_TABLE_FILE = "table1_actual_core_season_boundary_dates_1981_2025.csv"
REGIONAL_FACTS_FILE = "table2_regional_core_season_boundary_differences_1981_2025.csv"
POOLED_BOUNDARIES_FILE = "season_boundaries_pan_india_1981_2025.csv"
OPTIONAL_COVERAGE_FILE = "section5_annual_daily_coverage_audit_1981_2025.csv"

# Exact Table-II metric names from the upstream Section-4 module.
METRIC_SPECS = [
    ("annual_daily_temp_avg_c", "Annual mean temperature", "°C", "The strongest and clearest overall signal is warming."),
    ("annual_daily_temp_max_c", "Annual hottest-day temperature", "°C", "Warming of hot extremes is widespread, but not universal."),
    ("annual_daily_temp_min_c", "Annual coldest-day temperature", "°C", "Cold extremes show a more spatially mixed pattern than annual mean temperature."),
    ("annual_rain_total_avg_mm", "Annual rainfall total", "mm", "Increasing rainfall is more common than decreasing rainfall among locations with qualifying trends, but this is not evidence of uniform rainfall intensification across India."),
    ("annual_daily_rain_avg_mm_day", "Annual average daily rainfall", "mm/day", "The annual average daily-rainfall result provides a rate-based complement to annual accumulated rainfall."),
    ("monsoon_daily_rain_avg_mm_day", "Monsoon mean daily rainfall", "mm/day", "Monsoon rainfall intensity has mixed regional trends."),
    ("monsoon_seasonal_rain_total_avg_mm", "Monsoon seasonal rainfall total, average", "mm", "Monsoon accumulation is increasing in more locations than decreasing."),
    ("monsoon_seasonal_rain_total_max_mm", "Monsoon seasonal rainfall total, maximum", "mm", "The upper end of monsoon accumulation is increasing in many locations."),
    ("monsoon_seasonal_rain_total_min_mm", "Monsoon seasonal rainfall total, minimum", "mm", "The lower end of monsoon accumulation is also changing."),
    ("winter_daily_temp_max_c", "Winter hottest-day temperature", "°C", "Winter hottest-day trends are comparatively mixed."),
    ("winter_daily_temp_min_c", "Winter coldest-day temperature", "°C", "Winter cold extremes are warming more often than cooling."),
]

# Same eight-event order as the Section-4 eight-panel map / supplied date table.
BOUNDARY_SPECS = [
    ("winter_start", "Winter onset", "core"),
    ("winter_end", "Winter withdrawal", "core"),
    ("pre_monsoon_start_doy", "Pre-monsoon onset", "transition"),
    ("pre_monsoon_end_doy", "Pre-monsoon withdrawal", "transition"),
    ("monsoon_start", "Monsoon onset", "core"),
    ("monsoon_end", "Monsoon withdrawal", "core"),
    ("post_monsoon_start_doy", "Post-monsoon onset", "transition"),
    ("post_monsoon_end_doy", "Post-monsoon withdrawal", "transition"),
]

# Exact coordinate group order and labels from Section-4 `_s4_region`.
REGION_ORDER = [
    "South peninsula (<21.5N)",
    "North-east (>=89.75E)",
    "West Bengal, Bihar & Sikkim (87-89.75E)",
    "Himalaya / far north (>=29.5N)",
    "Other",
]
REGION_DISPLAY = {
    "South peninsula (<21.5N)": "South peninsula",
    "North-east (>=89.75E)": "North-east",
    "West Bengal, Bihar & Sikkim (87-89.75E)": "West Bengal, Bihar and Sikkim",
    "Himalaya / far north (>=29.5N)": "Himalaya / far north",
    "Other": "Other regions",
}


class ReportInputError(RuntimeError):
    """Raised when required upstream result files are absent or inconsistent."""


def _read_csv(path: Path, required: bool = True) -> pd.DataFrame | None:
    if not path.is_file():
        if required:
            raise ReportInputError(
                f"Required upstream result is missing: {path}\n"
                "Run the existing Sections 3–4 / Table-II analysis first, or set --output-dir."
            )
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        raise ReportInputError(f"Could not read {path}: {type(exc).__name__}: {exc}") from exc


def _require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ReportInputError(f"{label} is missing required columns: {missing}")


def _as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y", "t"}


def _fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError, OverflowError):
        return "NA"


def _fmt_slope(value: Any, unit: str, decimals: int = 2) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return "Not available"
    if not np.isfinite(value):
        return "Not available"
    return f"{value:+.{decimals}f} {unit}"


def _fmt_percent(value: Any) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return "NA"
    return f"{value:.2f}%" if np.isfinite(value) else "NA"


# ---------------------------------------------------------------------------
# Exact copies of small Section-4 helper definitions (same formulas / labels).
# ---------------------------------------------------------------------------
def _s4_circular_median(values: pd.Series | list[float] | np.ndarray) -> float:
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    values = values[np.isfinite(values) & (values >= 1.0) & (values <= 365.0)]
    if not len(values):
        return np.nan
    angle = 2 * np.pi * (values - 1.0) / 365.0
    z = np.exp(1j * angle).mean()
    ref = float(np.angle(z) * 365.0 / (2.0 * np.pi) + 1.0) if abs(z) > 1e-10 else float(values[0])
    delta = (values - ref + 182.5) % 365.0 - 182.5
    return float((ref + np.median(delta) - 1.0) % 365.0 + 1.0)


def _s4_wrap_diff(value: float, reference: float) -> float:
    if not np.isfinite(value) or not np.isfinite(reference):
        return np.nan
    return float((float(value) - float(reference) + 182.5) % 365.0 - 182.5)


def _s4_doy_label(value: float) -> str:
    if not np.isfinite(value):
        return "Not identified"
    doy = (int(round(value)) - 1) % 365 + 1
    return (pd.Timestamp("2023-01-01") + pd.Timedelta(days=doy - 1)).strftime("%d %b")


def _s4_region(lat: Any, lon: Any) -> str:
    """Exact Section-4 coordinate region rules; do not replace with state maps."""
    if pd.isna(lat) or pd.isna(lon):
        return "Unknown"
    if lat >= 29.5:
        return "Himalaya / far north (>=29.5N)"
    if lat < 21.5:
        return "South peninsula (<21.5N)"
    if lon >= 89.75:
        return "North-east (>=89.75E)"
    if lon >= 87:
        return "West Bengal, Bihar & Sikkim (87-89.75E)"
    return "Other"


def _load_and_validate_inputs(out_dir: Path) -> dict[str, pd.DataFrame | None]:
    paths = {
        "trends": out_dir / TREND_FILE,
        "core_boundary_table": out_dir / CORE_BOUNDARY_TABLE_FILE,
        "regional_facts": out_dir / REGIONAL_FACTS_FILE,
        "pooled_boundaries": out_dir / POOLED_BOUNDARIES_FILE,
        "coverage_audit": out_dir / OPTIONAL_COVERAGE_FILE,
    }
    data = {
        "trends": _read_csv(paths["trends"]),
        "core_boundary_table": _read_csv(paths["core_boundary_table"]),
        "regional_facts": _read_csv(paths["regional_facts"]),
        "pooled_boundaries": _read_csv(paths["pooled_boundaries"]),
        "coverage_audit": _read_csv(paths["coverage_audit"], required=False),
    }
    _require_columns(
        data["trends"],
        {"name", "window_type", "metric", "status", "mmk_p_value", "tfpw_mk_p_value", "sen_slope_per_decade"},
        TREND_FILE,
    )
    _require_columns(
        data["core_boundary_table"],
        {"Season boundary", "All-India median date", "Locations with boundary identified",
         "More than 30 days from median", "Boundary not identified"},
        CORE_BOUNDARY_TABLE_FILE,
    )
    _require_columns(
        data["regional_facts"],
        {"Season boundary", "Reference date", "Region", "Total locations", "Identified locations",
         "Later than median", "Earlier than median", "Not identified"},
        REGIONAL_FACTS_FILE,
    )
    _require_columns(
        data["pooled_boundaries"],
        {"name", "lat", "long", *[spec[0] for spec in BOUNDARY_SPECS]},
        POOLED_BOUNDARIES_FILE,
    )
    for key in ("core_boundary_table", "regional_facts", "pooled_boundaries"):
        if data[key].empty:
            raise ReportInputError(f"Required upstream file is empty: {paths[key]}")
    return data


def _select_10yr_trends(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    window = out["window_type"].astype("string").str.strip().str.lower()
    out = out.loc[window.eq("10 yr (step=1)")].copy()
    if out.empty:
        possible = sorted(frame["window_type"].dropna().astype(str).unique().tolist())
        raise ReportInputError(
            "No rows with window_type='10 yr (step=1)' were found in Table-II trends. "
            f"Available values: {possible}"
        )
    out["mmk_p_value"] = pd.to_numeric(out["mmk_p_value"], errors="coerce")
    out["tfpw_mk_p_value"] = pd.to_numeric(out["tfpw_mk_p_value"], errors="coerce")
    out["sen_slope_per_decade"] = pd.to_numeric(out["sen_slope_per_decade"], errors="coerce")
    out["status_norm"] = out["status"].astype("string").str.strip().str.lower()
    status_ok = out["status_norm"].eq("ok")
    finite_tests = np.isfinite(out["mmk_p_value"]) & np.isfinite(out["tfpw_mk_p_value"])
    out["valid_diagnostic"] = status_ok & finite_tests
    # Preserve the exact upstream joint rule, using both stored p-values.
    out["joint_significant_report"] = (
        out["valid_diagnostic"]
        & out["mmk_p_value"].lt(ALPHA)
        & out["tfpw_mk_p_value"].lt(ALPHA)
    )
    # A qualifying trend must also have the upstream original-series Sen slope.
    out["qualifying_with_slope"] = out["joint_significant_report"] & np.isfinite(out["sen_slope_per_decade"])
    missing_qualifying_slopes = out["joint_significant_report"] & ~np.isfinite(out["sen_slope_per_decade"])
    if missing_qualifying_slopes.any():
        sample = out.loc[missing_qualifying_slopes, ["name", "metric", "mmk_p_value", "tfpw_mk_p_value"]].head(8).to_dict("records")
        raise ReportInputError(
            "Upstream Table-II rows pass both p-value gates but have no reported Sen slope; "
            f"examples: {sample}"
        )
    if "joint_significant" in out.columns:
        stored_joint = out["joint_significant"].map(_as_bool)
        mismatch = stored_joint.ne(out["joint_significant_report"])
        if mismatch.any():
            sample = out.loc[mismatch, ["name", "metric", "mmk_p_value", "tfpw_mk_p_value", "joint_significant"]].head(8).to_dict("records")
            raise ReportInputError(
                "Stored `joint_significant` flags disagree with the MMK AND TFPW-MK p<0.05 rule; "
                f"examples: {sample}"
            )
    # Each metric must have at most one trend row per location.
    duplicated = out.duplicated(subset=["name", "metric"], keep=False)
    if duplicated.any():
        sample = out.loc[duplicated, ["name", "metric", "window_type"]].head(8).to_dict("records")
        raise ReportInputError(f"Duplicate 10-year trend rows for a location/metric; examples: {sample}")
    return out


def _trend_summary_rows(trends: pd.DataFrame) -> list[dict[str, Any]]:
    lookup = {metric: (label, unit, note) for metric, label, unit, note in METRIC_SPECS}
    summaries: list[dict[str, Any]] = []
    missing_metrics = []
    for metric, label, unit, note in METRIC_SPECS:
        group = trends.loc[trends["metric"].astype(str).eq(metric)].copy()
        if group.empty:
            missing_metrics.append(metric)
            summaries.append({
                "metric": metric, "label": label, "unit": unit, "note": note,
                "n_valid": 0, "n_increasing": 0, "n_decreasing": 0,
                "n_qualifying": 0, "median_slope": np.nan,
            })
            continue
        valid = group.loc[group["valid_diagnostic"]]
        qualifying = group.loc[group["qualifying_with_slope"]]
        slopes = qualifying["sen_slope_per_decade"].astype(float)
        summaries.append({
            "metric": metric,
            "label": label,
            "unit": unit,
            "note": note,
            "n_valid": int(valid["name"].nunique()),
            "n_increasing": int((slopes > 0).sum()),
            "n_decreasing": int((slopes < 0).sum()),
            "n_zero": int((slopes == 0).sum()),
            "n_qualifying": int(qualifying["name"].nunique()),
            "median_slope": float(slopes.median()) if len(slopes) else np.nan,
        })
    if missing_metrics:
        raise ReportInputError(
            "The Table-II trend CSV is missing one or more expected metrics: "
            + ", ".join(missing_metrics)
        )
    return summaries


def _validate_core_table(core_table: pd.DataFrame, pooled: pd.DataFrame) -> list[str]:
    """Ensure copied date/count rows agree with the same pooled Section-4 file."""
    labels_to_col = {
        "Winter onset": "winter_start",
        "Winter withdrawal": "winter_end",
        "Monsoon onset": "monsoon_start",
        "Monsoon withdrawal": "monsoon_end",
    }
    discrepancies: list[str] = []
    if core_table["Season boundary"].duplicated().any():
        raise ReportInputError("Core boundary table contains duplicate Season boundary rows.")
    for label, col in labels_to_col.items():
        row = core_table.loc[core_table["Season boundary"].astype(str).eq(label)]
        if row.empty:
            discrepancies.append(f"Core Table 1 row missing: {label}")
            continue
        vals = pd.to_numeric(pooled[col], errors="coerce")
        vals = vals.where(vals.between(1, 365))
        identified = int(vals.notna().sum())
        table_n = int(pd.to_numeric(row.iloc[0]["Locations with boundary identified"], errors="coerce"))
        if identified != table_n:
            discrepancies.append(
                f"{label}: pooled CSV has {identified} identified but Table 1 reports {table_n}"
            )
    return discrepancies


def _boundary_summary(pooled: pd.DataFrame, core_table: pd.DataFrame) -> tuple[list[dict[str, Any]], int]:
    d = pooled.copy()
    if d["name"].astype(str).duplicated().any():
        raise ReportInputError("Pooled Section-4 climatology has duplicate location names.")
    d["lat"] = pd.to_numeric(d["lat"], errors="coerce")
    d["long"] = pd.to_numeric(d["long"], errors="coerce")
    d["region_report"] = [_s4_region(a, o) for a, o in zip(d["lat"], d["long"])]
    n_locations = int(d["name"].nunique())

    core_lookup = {
        str(row["Season boundary"]): row
        for _, row in core_table.iterrows()
    }
    rows: list[dict[str, Any]] = []
    for col, label, kind in BOUNDARY_SPECS:
        values = pd.to_numeric(d[col], errors="coerce")
        values = values.where(values.between(1, 365))
        n_identified = int(values.notna().sum())
        median = _s4_circular_median(values)
        diffs = np.asarray([
            _s4_wrap_diff(float(v), median) if np.isfinite(v) and np.isfinite(median) else np.nan
            for v in values.to_numpy(dtype=float)
        ], dtype=float)
        n_far = int(np.sum(np.isfinite(diffs) & (np.abs(diffs) > MEDIAN_DEPARTURE_DAYS)))
        n_missing = n_locations - n_identified
        row = {
            "Season boundary": label,
            "All-India median date": _s4_doy_label(median),
            "Locations with boundary identified": n_identified,
            "More than 30 days from median": n_far,
            "Boundary not identified": n_missing,
        }
        # For the six core boundaries, keep the exact upstream Table-1 values.
        if kind == "core" and label in core_lookup:
            source = core_lookup[label]
            row = {
                "Season boundary": label,
                "All-India median date": str(source["All-India median date"]),
                "Locations with boundary identified": int(source["Locations with boundary identified"]),
                "More than 30 days from median": int(source["More than 30 days from median"]),
                "Boundary not identified": int(source["Boundary not identified"]),
            }
            # Fail on meaningful divergence rather than silently printing mismatched results.
            if (row["Locations with boundary identified"] != n_identified
                    or row["Boundary not identified"] != n_missing
                    or row["More than 30 days from median"] != n_far
                    or row["All-India median date"] != _s4_doy_label(median)):
                raise ReportInputError(
                    f"Pooled boundaries and core Table-1 results disagree for {label}: "
                    f"pooled=({ _s4_doy_label(median) }, identified={n_identified}, >30d={n_far}, missing={n_missing}); "
                    f"table1=({row['All-India median date']}, identified={row['Locations with boundary identified']}, "
                    f">30d={row['More than 30 days from median']}, missing={row['Boundary not identified']})"
                )
        rows.append(row)
    return rows, n_locations


def _regional_row(regional: pd.DataFrame, event_label: str, region: str) -> pd.Series | None:
    q = regional.loc[
        regional["Season boundary"].astype(str).eq(event_label)
        & regional["Region"].astype(str).eq(region)
    ]
    if len(q) > 1:
        raise ReportInputError(f"Duplicate regional facts for {event_label} / {region}.")
    return None if q.empty else q.iloc[0]


def _regional_sections(regional: pd.DataFrame, pooled: pd.DataFrame) -> tuple[list[str], list[str]]:
    onset_lines: list[str] = []
    withdrawal_lines: list[str] = []

    onset_rows = [
        _regional_row(regional, "Monsoon onset", region) for region in REGION_ORDER
    ]
    withdrawal_rows = [
        _regional_row(regional, "Monsoon withdrawal", region) for region in REGION_ORDER
    ]
    if any(row is None for row in onset_rows) or any(row is None for row in withdrawal_rows):
        raise ReportInputError(
            "Regional Section-4 facts are missing one or more expected monsoon onset/withdrawal regions."
        )

    onset_date = str(onset_rows[0]["Reference date"])
    withdrawal_date = str(withdrawal_rows[0]["Reference date"])
    onset_lines.append(f"Monsoon onset (all-India median: {onset_date}):")
    for region, row in zip(REGION_ORDER, onset_rows):
        earlier = int(pd.to_numeric(row["Earlier than median"], errors="coerce"))
        later = int(pd.to_numeric(row["Later than median"], errors="coerce"))
        identified = int(pd.to_numeric(row["Identified locations"], errors="coerce"))
        if earlier > later:
            direction, count = "earlier", earlier
        elif later > earlier:
            direction, count = "later", later
        else:
            direction, count = "equally split", earlier + later
        if direction == "equally split":
            text = f"{count} of {identified} identified locations are split equally around the median."
        else:
            text = f"{count} of {identified} identified locations have {direction} onset than the all-India median."
        onset_lines.append(f"  - {REGION_DISPLAY[region]}: {text}")

    withdrawal_lines.append(f"Monsoon withdrawal (all-India median: {withdrawal_date}):")
    for region, row in zip(REGION_ORDER, withdrawal_rows):
        earlier = int(pd.to_numeric(row["Earlier than median"], errors="coerce"))
        later = int(pd.to_numeric(row["Later than median"], errors="coerce"))
        identified = int(pd.to_numeric(row["Identified locations"], errors="coerce"))
        if earlier > later:
            direction, count = "earlier", earlier
        elif later > earlier:
            direction, count = "later", later
        else:
            direction, count = "equally split", earlier + later
        if direction == "equally split":
            text = f"{count} of {identified} identified locations are split equally around the median."
        else:
            text = f"{count} of {identified} identified locations have {direction} withdrawal than the all-India median."
        withdrawal_lines.append(f"  - {REGION_DISPLAY[region]}: {text}")

    # The screenshot's pre-monsoon identification count is based on the actual
    # transition being present: both its onset and withdrawal must be available.
    d = pooled.copy()
    d["lat"] = pd.to_numeric(d["lat"], errors="coerce")
    d["long"] = pd.to_numeric(d["long"], errors="coerce")
    d["region_report"] = [_s4_region(a, o) for a, o in zip(d["lat"], d["long"])]
    pstart = pd.to_numeric(d["pre_monsoon_start_doy"], errors="coerce")
    pend = pd.to_numeric(d["pre_monsoon_end_doy"], errors="coerce")
    exists = pstart.between(1, 365) & pend.between(1, 365)
    pre_lines = ["Pre-monsoon identification (both transition boundaries identified):"]
    for region in REGION_ORDER:
        g = d.loc[d["region_report"].eq(region)]
        count = int(exists.loc[g.index].sum())
        pre_lines.append(
            f"  - {REGION_DISPLAY[region]}: boundaries identified at {count} of {len(g)} locations."
        )
    return onset_lines, withdrawal_lines + ["", *pre_lines]


def _optional_coverage_lines(coverage: pd.DataFrame | None) -> list[str]:
    if coverage is None:
        return [
            "Separate Section-5 annual coverage audit: not found in the output folder; no cohort note appended."
        ]
    _require_columns(
        coverage,
        {"name", "year", "temperature_annual_accepted", "rainfall_annual_accepted"},
        OPTIONAL_COVERAGE_FILE,
    )
    d = coverage.copy()
    d["temperature_annual_accepted"] = d["temperature_annual_accepted"].map(_as_bool)
    d["rainfall_annual_accepted"] = d["rainfall_annual_accepted"].map(_as_bool)
    d["year"] = pd.to_numeric(d["year"], errors="coerce")
    if d["name"].duplicated().any() and d.duplicated(["name", "year"]).any():
        raise ReportInputError("Section-5 coverage audit contains duplicate name-year rows.")
    n_temp = d.groupby("name")["temperature_annual_accepted"].sum()
    n_rain = d.groupby("name")["rainfall_annual_accepted"].sum()
    lines = [
        "Separate Section-5 annual-coverage audit (90% complete-day annual acceptance; distinct from Table II):",
        f"  Locations audited: {d['name'].nunique():,}",
    ]
    for label, counts in (("Temperature", n_temp), ("Rainfall", n_rain)):
        distribution = counts.value_counts().sort_index()
        summary = ", ".join(f"{int(k)} accepted years: {int(v):,} locations" for k, v in distribution.items())
        lines.append(f"  {label}: {summary}")
    common = n_temp.index.intersection(n_rain.index)
    same = bool((n_temp.loc[common].sort_index() == n_rain.loc[common].sort_index()).all()) and len(common) == len(n_temp) == len(n_rain)
    if same:
        common_mask = d.pivot(index="name", columns="year", values="temperature_annual_accepted").reindex(index=common)
        year_cols = [c for c in common_mask.columns if START_YEAR <= int(c) <= END_YEAR]
        failed_years = []
        for year in year_cols:
            if (~common_mask[year].astype(bool)).any():
                failed_years.append(int(year))
        if failed_years:
            lines.append("  Common rejected years across the location cohort: " + ", ".join(map(str, failed_years)))
        lines.append("  Temperature and rainfall annual acceptance masks match for all audited locations.")
    else:
        lines.append("  Temperature and rainfall annual acceptance masks differ; see the source audit CSV.")
    lines.append("  These Section-5 cohorts are not substituted for the stricter Table-II annual-bin/window eligibility.")
    return lines


def build_report(data: dict[str, pd.DataFrame | None]) -> str:
    trends_raw = data["trends"]
    core_table = data["core_boundary_table"]
    regional = data["regional_facts"]
    pooled = data["pooled_boundaries"]
    coverage = data["coverage_audit"]

    trends = _select_10yr_trends(trends_raw)
    summaries = _trend_summary_rows(trends)
    boundary_rows, n_locations = _boundary_summary(pooled, core_table)
    core_discrepancies = _validate_core_table(core_table, pooled)
    onset_lines, withdrawal_and_pre_lines = _regional_sections(regional, pooled)

    lines: list[str] = []
    lines.append("PAN-INDIA CLIMATOLOGICAL SUMMARY | 1981–2025")
    lines.append("=" * 72)
    lines.append(
        "Counts are locations with qualifying diagnostics, not percentages of India's land area."
    )
    lines.append(f"Pooled Section-4 location records: {n_locations:,} unique locations.")
    lines.append("")

    # 1. Headline diagnostics, exactly the first screenshot's four metrics.
    lines.append("1. KEY ROLLING 10-YEAR TREND FINDINGS")
    lines.append("-" * 72)
    headline_metrics = [
        "annual_daily_temp_avg_c",
        "annual_daily_temp_max_c",
        "annual_daily_temp_min_c",
        "annual_rain_total_avg_mm",
    ]
    by_metric = {row["metric"]: row for row in summaries}
    for metric in headline_metrics:
        row = by_metric[metric]
        lines.append(row["label"])
        lines.append(f"  {row['n_increasing']:,} increasing")
        lines.append(
            f"  {row['n_decreasing']:,} decreasing; {row['n_qualifying']:,} locations with qualifying trends "
            f"out of {row['n_valid']:,} valid 10-year-window diagnostics."
        )
        lines.append(f"  {row['note']}")
        lines.append("")

    # 2. All trend counts and interpretive notes.
    lines.append("2. TREND-DIRECTION COUNTS ACROSS THE TABLE-II METRICS")
    lines.append("-" * 72)
    lines.append(f"{'Statistic':48s} {'Increasing':>11s} {'Decreasing':>11s} {'Qualifying':>11s}")
    lines.append("-" * 86)
    for row in summaries:
        lines.append(
            f"{row['label'][:48]:48s} {row['n_increasing']:11,d} {row['n_decreasing']:11,d} {row['n_qualifying']:11,d}"
        )
        lines.append(f"  Interpretation: {row['note']}")
    lines.append("")

    # 3. Median Sen slopes only among locations with both tests < 0.05.
    lines.append("3. HOW LARGE ARE THE TRENDS?")
    lines.append("-" * 72)
    lines.append(
        "Median original-series Sen slopes among locations passing BOTH Hamed–Rao MMK "
        "and Yue–Wang TFPW-MK (p < 0.05), across the overlapping 10-year statistics:"
    )
    lines.append(f"{'Statistic':48s} {'Median Sen slope per decade':>30s}")
    lines.append("-" * 82)
    for row in summaries:
        unit = row["unit"]
        decimals = 3 if row["metric"] in {"winter_daily_temp_max_c", "winter_daily_temp_min_c"} else 2
        slope_text = _fmt_slope(row["median_slope"], unit, decimals=decimals)
        lines.append(f"{row['label'][:48]:48s} {slope_text:>30s}")
    lines.append("")

    # 4. Eight actual pooled boundary/transition date rows.
    lines.append("4. ACTUAL SEASONAL BOUNDARY DATES ACROSS INDIA")
    lines.append("-" * 72)
    lines.append(
        "The dates are circular medians of inferred location-specific pooled 1981–2025 boundaries. "
        "They are not fixed-calendar definitions or official IMD dates."
    )
    lines.append("")
    lines.append(
        f"{'Season boundary':29s} {'All-India median':>17s} {'Identified':>13s} "
        f"{'More than 30 d':>15s} {'Not identified':>16s}"
    )
    lines.append("-" * 96)
    for row in boundary_rows:
        lines.append(
            f"{row['Season boundary'][:29]:29s} {row['All-India median date']:>17s} "
            f"{row['Locations with boundary identified']:13,d} "
            f"{row['More than 30 days from median']:15,d} "
            f"{row['Boundary not identified']:16,d}"
        )
    lines.append("")
    lines.append("Interpretation notes:")
    lines.append("  - Winter and monsoon are core-season boundaries identified by the Section-4 role rules.")
    lines.append("  - Pre-/post-monsoon are adjacent chronological transition segments, not additional core-season labels.")
    lines.append("  - The >30-day count uses the Section-4 circular DOY departure from the all-India circular median.")
    lines.append("")

    # 5. Regional monsoon timing and pre-monsoon existence, all from Section 4 outputs.
    lines.append("5. REGIONAL DIFFERENCES SUPPORTED BY THE ACTUAL VALUES")
    lines.append("-" * 72)
    lines.append("Regional counts use the same coordinate-box group definitions as Section 4.")
    lines.append("")
    lines.extend(onset_lines)
    lines.append("")
    lines.extend(withdrawal_and_pre_lines)
    lines.append("")

    # 6. Reproducibility / input consistency notes.
    lines.append("6. COVERAGE AND METHODOLOGY NOTES")
    lines.append("-" * 72)
    lines.append(
        "Table-II rolling-window significance is taken from the existing Section-4 output; "
        "both MMK and TFPW-MK p-values must be below 0.05. The median Sen slope is calculated "
        "only from the upstream reported slopes for those qualifying locations."
    )
    lines.append(
        "The annual series underlying Table II require all 365 literal DOY bins for each included year; "
        "February 29 remains at DOY 60, DOY 366 is excluded, missing bins are not imputed, and "
        "rainfall is not rescaled. A 10-year window is used only when all ten consecutive annual "
        "values are present."
    )
    lines.append(
        "The 10-year windows advance by one year and overlap by nine years. The trend diagnostic "
        "therefore describes the overlapping window statistic; these trend points are not independent."
    )
    lines.append(
        "Section-4 boundary medians and regional comparisons use the pooled climatology CSV and "
        "the same circular-DOY and coordinate-region definitions as the source module."
    )
    if core_discrepancies:
        lines.append("Consistency warnings:")
        lines.extend(f"  - {item}" for item in core_discrepancies)
    else:
        lines.append("Consistency check: the four core boundary identified counts agree between pooled Section-4 data and Table 1.")
    lines.extend(_optional_coverage_lines(coverage))
    lines.append("")
    lines.append("END OF REPORT")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a Pan-India 1981–2025 summary TXT from existing Section-3/4 CSV outputs.")
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUT,
        help=f"Directory containing upstream Section-4/Table-II CSVs (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--output-file", type=Path, default=None,
        help="TXT destination (default: <output-dir>/" + REPORT_NAME + ")",
    )
    args = parser.parse_args(argv)
    out_dir = args.output_dir.expanduser().resolve()
    report_path = (args.output_file.expanduser().resolve() if args.output_file else out_dir / REPORT_NAME)

    try:
        data = _load_and_validate_inputs(out_dir)
        report = build_report(data)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = report_path.with_suffix(report_path.suffix + ".tmp")
        tmp_path.write_text(report, encoding="utf-8")
        tmp_path.replace(report_path)
    except Exception as exc:
        print(f"[Summary report ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(f"[Summary report] Written: {report_path}")
    print(f"[Summary report] Size: {report_path.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
