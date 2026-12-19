"""Optional temperature + rainfall roles on top of ``seasons.discover`` (manuscript Section 4).

    fit = discover(profile, [temp, rain])
    roles = core_seasons(profile, fit, temp, rain)
    roles["events"]       # winter/monsoon/summer start & end DOY (NaN when not identified)
    roles["transitions"]  # pre/post-monsoon segments with relative wetness
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .seasons import circular_phase_mask, to_365_doy

__all__ = ["core_seasons", "refresh_observed", "circular_median", "wrap_diff"]

EVENTS = ("winter_start", "winter_end", "summer_start", "summer_end", "monsoon_start", "monsoon_end")


def core_seasons(profile, fit, temp="temperature_2m_celsius", rain="precipitation_mm", rainfall_baseline=None):
    """Circular segment-role classifier for core winter, monsoon and summer.

    The first and last linear DOY runs are first tested together as one circular
    edge segment. If that segment is uniquely coldest, it is winter. Monsoon is the
    uniquely highest-median-rainfall non-winter segment longer than W, accepted only
    when its median daily rainfall and the annual rainfall total are positive (the
    baseline z-score is a diagnostic only). Summer is the uniquely hottest segment
    remaining. Failed roles stay unidentified; no calendar fallback is used.

    ``rainfall_baseline`` may carry ``annual_rain_total_mm`` (default: profile sum)
    and ``mean``/``std``/``n`` for the diagnostic z-score.
    """
    events = {key: np.nan for key in EVENTS}
    linear_segments = list(fit.get("segments", [])) if fit else []
    if not linear_segments or profile is None:
        return {
            "events": events,
            "identified": {"winter": False, "summer": False, "monsoon": False},
            "reason": {"winter": "no_valid_segments", "summer": "no_valid_segments", "monsoon": "no_valid_segments"},
            "candidate_monsoon": None, "diagnostics": {}, "season_segment_stats": {},
            "transitions": {"pre_monsoon": {}, "post_monsoon": {}},
            "status": "0_of_3_core_seasons_identified",
        }

    temp_arr = profile[temp].to_numpy(float)
    rain_arr = profile[rain].to_numpy(float)
    W = int(fit.get("dynamic_window_days", 15))
    first, last = linear_segments[0], linear_segments[-1]
    edge_ids_match = len(linear_segments) > 1 and int(first["cluster_id"]) == int(last["cluster_id"])

    def _values_for_segment(segment, key, fallback_array):
        observed_key = "observed_daily_temp_values" if key == "temp" else "observed_daily_rain_values"
        observed = np.asarray(segment.get(observed_key, []), dtype=float)
        observed = observed[np.isfinite(observed)]
        if observed.size:
            return observed
        indices = np.asarray(segment.get("indices", []), dtype=int)
        values = np.asarray(fallback_array, dtype=float)[indices]
        return values[np.isfinite(values)]

    def _segment_stats(segment, *, start=None, end=None, indices=None, edge_parts=None):
        if edge_parts is not None:
            temp_parts = [_values_for_segment(part, "temp", temp_arr) for part in edge_parts]
            rain_parts = [_values_for_segment(part, "rain", rain_arr) for part in edge_parts]
            tv = np.concatenate([x for x in temp_parts if x.size]) if any(x.size for x in temp_parts) else np.asarray([], dtype=float)
            rv = np.concatenate([x for x in rain_parts if x.size]) if any(x.size for x in rain_parts) else np.asarray([], dtype=float)
            duration = int(sum(int(part["duration_days"]) for part in edge_parts))
        else:
            tv = _values_for_segment(segment, "temp", temp_arr)
            rv = _values_for_segment(segment, "rain", rain_arr)
            duration = int(segment["duration_days"])
        if tv.size == 0 and indices is not None:
            tv = temp_arr[np.asarray(indices, dtype=int)]
        if rv.size == 0 and indices is not None:
            rv = rain_arr[np.asarray(indices, dtype=int)]
        return {
            "cluster_id": int(segment["cluster_id"]),
            "start_doy": int(start if start is not None else segment["start_doy"]),
            "end_doy": int(end if end is not None else segment["end_doy"]),
            "duration_days": duration,
            "median_daily_temp_c": float(np.median(tv)) if tv.size else float(segment.get("median_daily_temp_c", np.nan)),
            "mean_daily_temp_c": float(np.mean(tv)) if tv.size else float(segment.get("mean_daily_temp_c", np.nan)),
            "median_daily_rain_mm": float(np.median(rv)) if rv.size else float(segment.get("median_daily_rain_mm", np.nan)),
            "mean_daily_rain_mm": float(np.mean(rv)) if rv.size else float(segment.get("mean_daily_rain_mm", np.nan)),
            "total_rain_mm": float(np.sum(rv)) if rv.size else float(segment.get("total_rain_mm", np.nan)),
        }

    # Circular sequence: if first/last IDs match, combine them into one segment ordered last -> first.
    if edge_ids_match:
        edge_segment = _segment_stats(
            first, start=last["start_doy"], end=first["end_doy"],
            indices=np.r_[first["indices"], last["indices"]], edge_parts=(first, last),
        )
        circular_segments = [edge_segment] + [_segment_stats(seg) for seg in linear_segments[1:-1]]
    else:
        circular_segments = [_segment_stats(seg) for seg in linear_segments]
        edge_segment = None

    winter_ok = False
    winter_median_temp = np.nan
    winter_stats = None
    winter_circular_index = None
    if edge_ids_match and len(circular_segments) > 1:
        winter_median_temp = float(edge_segment["median_daily_temp_c"])
        competing_temp_medians = [float(seg["median_daily_temp_c"]) for seg in circular_segments[1:]]
        winter_ok = bool(
            competing_temp_medians
            and np.isfinite(winter_median_temp)
            and all(winter_median_temp < value and not np.isclose(winter_median_temp, value)
                    for value in competing_temp_medians)
        )
        if winter_ok:
            winter_stats = dict(edge_segment)
            winter_stats["start_doy"] = int(last["start_doy"])
            winter_stats["end_doy"] = int(first["end_doy"])
            winter_circular_index = 0
            events["winter_start"] = float(last["start_doy"])
            events["winter_end"] = float(first["end_doy"])

    nonwinter_indices = [i for i in range(len(circular_segments)) if not (winter_ok and i == 0)]
    monsoon_candidates = [i for i in nonwinter_indices if circular_segments[i]["duration_days"] > W]
    candidate_monsoon_max_median = (
        float(max(circular_segments[i]["median_daily_rain_mm"] for i in monsoon_candidates))
        if monsoon_candidates else np.nan
    )
    candidate_monsoon_idx = None
    candidate_monsoon = None
    monsoon_candidate_selection_reason = "no_eligible_nonwinter_segment"
    if monsoon_candidates:
        highest_rain_matches = [
            i for i in monsoon_candidates
            if np.isclose(float(circular_segments[i]["median_daily_rain_mm"]), candidate_monsoon_max_median,
                          rtol=1e-9, atol=1e-10)
        ]
        if len(highest_rain_matches) == 1:
            candidate_monsoon_idx = highest_rain_matches[0]
            monsoon_candidate_selection_reason = "unique_highest_median_daily_rainfall"
            candidate_monsoon = dict(circular_segments[candidate_monsoon_idx])
            candidate_monsoon["segment_index"] = int(candidate_monsoon_idx)
        else:
            monsoon_candidate_selection_reason = "highest_median_daily_rainfall_not_unique"

    baseline = rainfall_baseline or {}
    annual_rain_total = float(baseline.get("annual_rain_total_mm", np.sum(rain_arr)))
    baseline_mean = float(baseline.get("mean", np.nan))
    baseline_std = float(baseline.get("std", np.nan))
    baseline_n = int(baseline.get("n", 0) or 0)

    candidate_rate = float(candidate_monsoon["median_daily_rain_mm"]) if candidate_monsoon else np.nan
    candidate_z = np.nan
    if (candidate_monsoon is not None and baseline_n >= 2
            and np.isfinite(baseline_mean) and np.isfinite(baseline_std)
            and baseline_std > 0 and np.isfinite(candidate_rate)):
        candidate_z = float((candidate_rate - baseline_mean) / baseline_std)  # diagnostic only, never a gate

    eligible_rain_medians = sorted(
        [float(circular_segments[i]["median_daily_rain_mm"]) for i in monsoon_candidates
         if np.isfinite(circular_segments[i]["median_daily_rain_mm"])],
        reverse=True,
    )
    runner_up_median = eligible_rain_medians[1] if len(eligible_rain_medians) > 1 else np.nan
    rainfall_gap = candidate_rate - runner_up_median if np.isfinite(candidate_rate) and np.isfinite(runner_up_median) else np.nan
    rainfall_ratio = (
        candidate_rate / runner_up_median
        if np.isfinite(candidate_rate) and np.isfinite(runner_up_median) and runner_up_median > 0
        else np.nan
    )
    candidate_duration_fraction = float(candidate_monsoon["duration_days"]) / 365.0 if candidate_monsoon else np.nan

    monsoon_ok = False
    monsoon_reason = monsoon_candidate_selection_reason
    if candidate_monsoon is not None:
        if not np.isfinite(annual_rain_total) or annual_rain_total <= 0:
            monsoon_reason = "zero_or_invalid_annual_rainfall"
        elif not np.isfinite(candidate_rate) or candidate_rate <= 0:
            monsoon_reason = "unique_wettest_segment_has_zero_or_invalid_median_rainfall"
        else:
            monsoon_ok = True
            monsoon_reason = "identified_unique_highest_median_rainfall_positive_total_no_zscore_gate"

    monsoon_idx = candidate_monsoon_idx if monsoon_ok else None
    if monsoon_ok and candidate_monsoon is not None:
        events["monsoon_start"] = float(candidate_monsoon["start_doy"])
        events["monsoon_end"] = float(candidate_monsoon["end_doy"])

    remaining_indices = [i for i in nonwinter_indices if monsoon_idx is None or i != monsoon_idx]
    summer_idx = None
    summer_ok = False
    summer_reason = "no_eligible_nonwinter_nonmonsoon_segment"
    summer_candidates = [i for i in remaining_indices if circular_segments[i]["duration_days"] > W]
    if summer_candidates:
        sorted_by_temp = sorted(summer_candidates, key=lambda i: float(circular_segments[i]["median_daily_temp_c"]), reverse=True)
        top = sorted_by_temp[0]
        top_temp = float(circular_segments[top]["median_daily_temp_c"])
        tied = [i for i in sorted_by_temp[1:]
                if np.isclose(float(circular_segments[i]["median_daily_temp_c"]), top_temp, rtol=1e-9, atol=1e-8)]
        if tied:
            summer_reason = "highest_median_temperature_not_unique"
        else:
            summer_idx = top
            summer_ok = True
            summer_reason = "identified"
            events["summer_start"] = float(circular_segments[top]["start_doy"])
            events["summer_end"] = float(circular_segments[top]["end_doy"])

    season_segment_stats = {}
    if winter_ok and winter_stats is not None:
        season_segment_stats["winter"] = winter_stats
    if monsoon_ok and monsoon_idx is not None:
        season_segment_stats["monsoon"] = dict(circular_segments[monsoon_idx])
    if summer_ok and summer_idx is not None:
        season_segment_stats["summer"] = dict(circular_segments[summer_idx])

    # Immediate pre/post-monsoon segments are chronological transitions, never core seasons.
    transitions = {"pre_monsoon": {}, "post_monsoon": {}}
    if monsoon_ok and monsoon_idx is not None:
        mrate = float(circular_segments[monsoon_idx]["mean_daily_rain_mm"])
        for phase, idx in (
            ("pre_monsoon", (monsoon_idx - 1) % len(circular_segments)),
            ("post_monsoon", (monsoon_idx + 1) % len(circular_segments)),
        ):
            if (winter_ok and idx == winter_circular_index) or idx == summer_idx or idx == monsoon_idx:
                transitions[phase] = {"exists": False, "classification": "not_identified_as_distinct_transition"}
                continue
            seg = circular_segments[idx]
            rate = float(seg["mean_daily_rain_mm"])
            ratio = rate / mrate if mrate > 0 else np.nan
            if not np.isfinite(ratio):
                wet = "unknown"
            elif ratio <= 0.25:
                wet = "relatively_dry"
            elif ratio >= 0.50:
                wet = "relatively_wet"
            else:
                wet = "intermediate"
            transitions[phase] = {
                "exists": True, "classification": wet, "relative_wetness": wet,
                "cluster_id": int(seg["cluster_id"]), "start_doy": int(seg["start_doy"]),
                "end_doy": int(seg["end_doy"]), "duration_days": int(seg["duration_days"]),
                "mean_temp_c": float(seg["mean_daily_temp_c"]), "mean_rain_mm_day": rate,
                "rain_total_mm": float(seg["total_rain_mm"]),
                "precip_rate_ratio_to_monsoon": float(ratio) if np.isfinite(ratio) else np.nan,
                "annual_precip_share_pct": 100.0 * float(seg["total_rain_mm"]) / annual_rain_total
                    if np.isfinite(annual_rain_total) and annual_rain_total > 0 else np.nan,
            }

    winter_reason = "identified" if winter_ok else (
        "first_last_cluster_ids_do_not_match" if not edge_ids_match
        else "combined_edge_segment_median_temperature_not_uniquely_lowest"
    )
    identified_count = int(winter_ok) + int(monsoon_ok) + int(summer_ok)
    diagnostics = {
        "winter_combined_edge_median_temp_c": winter_median_temp,
        "annual_rain_total_mm": annual_rain_total,
        "monsoon_candidate_median_daily_rain_mm": candidate_rate,
        "monsoon_candidate_max_median_daily_rain_mm": candidate_monsoon_max_median,
        "monsoon_candidate_mean_daily_rain_mm": candidate_monsoon.get("mean_daily_rain_mm", np.nan) if candidate_monsoon else np.nan,
        "monsoon_candidate_total_rain_mm": candidate_monsoon.get("total_rain_mm", np.nan) if candidate_monsoon else np.nan,
        "monsoon_candidate_duration_days": candidate_monsoon.get("duration_days", np.nan) if candidate_monsoon else np.nan,
        "monsoon_candidate_zscore_diagnostic_only": candidate_z,
        "monsoon_candidate_runner_up_median_daily_rain_mm": runner_up_median,
        "monsoon_candidate_rainfall_gap_vs_runner_up_mm_day": rainfall_gap,
        "monsoon_candidate_rainfall_ratio_vs_runner_up": rainfall_ratio,
        "monsoon_candidate_duration_fraction_of_365d": candidate_duration_fraction,
        "monsoon_zscore_gate_applied": False,
        "monsoon_reference_mean_45y": baseline_mean,
        "monsoon_reference_std_45y": baseline_std,
        "monsoon_reference_n_45y": baseline_n,
        "monsoon_identification_reason": monsoon_reason,
        "winter_identification_reason": winter_reason,
        "summer_identification_reason": summer_reason,
        "winter_identified": bool(winter_ok),
        "summer_identified": bool(summer_ok),
        "monsoon_identified": bool(monsoon_ok),
        "n_core_seasons_identified": identified_count,
        "chronological_segment_count": int(fit.get("chronological_segment_count", len(linear_segments))),
        "dynamic_window_days": W,
    }
    return {
        "events": events,
        "identified": {"winter": winter_ok, "summer": summer_ok, "monsoon": monsoon_ok},
        "reason": {"winter": winter_reason, "monsoon": monsoon_reason, "summer": summer_reason},
        "ids": {
            "winter": int(winter_stats["cluster_id"]) if winter_ok and winter_stats else None,
            "monsoon": int(circular_segments[monsoon_idx]["cluster_id"]) if monsoon_ok and monsoon_idx is not None else None,
            "summer": int(circular_segments[summer_idx]["cluster_id"]) if summer_ok and summer_idx is not None else None,
            "pre_monsoon": transitions["pre_monsoon"].get("cluster_id"),
            "post_monsoon": transitions["post_monsoon"].get("cluster_id"),
        },
        "diagnostics": diagnostics,
        "candidate_monsoon": candidate_monsoon,
        "candidate_monsoon_max_median_daily_rain_mm": candidate_monsoon_max_median,
        "selected_monsoon_segment_index": monsoon_idx,
        "selected_summer_segment_index": summer_idx,
        "winter_segment_indices": [0, len(linear_segments) - 1] if winter_ok else [],
        "season_segment_stats": season_segment_stats,
        "transitions": transitions,
        "status": f"{identified_count}_of_3_core_seasons_identified",
    }


def refresh_observed(fit, year_daily, temp="temperature_2m_celsius", rain="precipitation_mm", time_col="time"):
    """For a single-year fit: attach observed daily temp/rain values to every segment.

    The 365-day profile may interpolate missing DOYs for fitting; ``core_seasons`` then
    uses these observed values (not the interpolated profile) for its medians.
    """
    fit = dict(fit)
    if year_daily is None or year_daily.empty:
        return fit
    daily = year_daily.copy()
    if "DOY365" not in daily.columns:
        daily["DOY365"] = to_365_doy(daily[time_col]).to_numpy()
    daily = daily.loc[pd.to_numeric(daily["DOY365"], errors="coerce").between(1, 365)].copy()
    daily["_temp_obs"] = pd.to_numeric(daily[temp], errors="coerce")
    daily["_rain_obs"] = pd.to_numeric(daily[rain], errors="coerce")
    refreshed = []
    for original in fit.get("segments", []):
        seg = dict(original)
        mask = circular_phase_mask(seg["start_doy"], seg["end_doy"],
                                   pd.to_numeric(daily["DOY365"], errors="coerce").to_numpy(float))
        part = daily.loc[mask]
        tv = part["_temp_obs"].dropna().to_numpy(float)
        rv = part["_rain_obs"].dropna().to_numpy(float)
        seg["observed_daily_temp_values"] = tv
        seg["observed_daily_rain_values"] = rv
        seg["observed_n_temp_days"] = int(tv.size)
        seg["observed_n_rain_days"] = int(rv.size)
        if tv.size:
            seg["median_daily_temp_c"] = float(np.median(tv))
            seg["mean_daily_temp_c"] = float(np.mean(tv))
        if rv.size:
            seg["median_daily_rain_mm"] = float(np.median(rv))
            seg["mean_daily_rain_mm"] = float(np.mean(rv))
            seg["total_rain_mm"] = float(np.sum(rv))
        refreshed.append(seg)
    fit["segments"] = refreshed
    return fit


def circular_median(values):
    """Median DOY on the 365-day circle (e.g. of annual onset dates)."""
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    if not len(values):
        return np.nan
    angle = 2 * np.pi * (values - 1.0) / 365.0
    z = np.exp(1j * angle).mean()
    ref = float(np.angle(z) * 365.0 / (2.0 * np.pi) + 1.0) if abs(z) > 1e-10 else float(values[0])
    delta = (values - ref + 182.5) % 365.0 - 182.5
    return float((ref + np.median(delta) - 1.0) % 365.0 + 1.0)


def wrap_diff(value, reference):
    """Signed circular difference ``value - reference`` in days, in [-182.5, 182.5)."""
    if not np.isfinite(value) or not np.isfinite(reference):
        return np.nan
    return float((float(value) - float(reference) + 182.5) % 365.0 - 182.5)
