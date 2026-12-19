"""Reference-free seasonality discovery on a 365-day climatological profile.

Ported from manuscript Module 3/4 (Sections 3-4). Nothing here knows about
temperature or rain: any numeric columns can be the feature space.

    daily  = to_daily(hourly, time_col="time", sum_cols=["precipitation_mm"])
    prof, n_doys = climatology(daily, ["temperature_2m_celsius", "precipitation_mm"])
    fit = discover(prof)            # k by inertia knee, then adaptive segmentation
    fit["segments"]                 # chronological runs on DOY 1..365
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from kneed import KneeLocator, find_shape
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

__all__ = ["to_365_doy", "circular_phase_mask", "circular_smooth", "to_daily", "climatology",
           "select_optimal_k", "segment_labels", "discover"]


def to_365_doy(times):
    """Literal Gregorian DOY: retain Feb 29 as 60; exclude only DOY 366."""
    dt = pd.to_datetime(pd.Series(times), errors="coerce")
    doy = dt.dt.day_of_year.astype(float)
    return doy.where(doy.le(365))


def circular_phase_mask(start_doy, end_doy, doys):
    """Inclusive circular mask on literal DOY 1..365; handles a New Year crossing."""
    values = pd.to_numeric(pd.Series(doys), errors="coerce").to_numpy(dtype=float)
    try:
        start, end = float(start_doy), float(end_doy)
    except (TypeError, ValueError, OverflowError):
        return np.zeros(len(values), dtype=bool)
    if not (np.isfinite(start) and np.isfinite(end)):
        return np.zeros(len(values), dtype=bool)
    start_i, end_i = int(round(start)), int(round(end))
    if not (1 <= start_i <= 365 and 1 <= end_i <= 365):
        return np.zeros(len(values), dtype=bool)
    valid = np.isfinite(values) & (values >= 1) & (values <= 365)
    span = (end_i - start_i) % 365 + 1
    delta = np.zeros(len(values), dtype=int)
    delta[valid] = (values[valid].astype(int) - start_i) % 365
    return valid & (delta < span)


def circular_smooth(values, window):
    """Circular centered moving average; DOY 365 and DOY 1 are neighbours."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        return arr.copy()
    w = max(1, int(window))
    if w % 2 == 0:
        w += 1
    if w == 1:
        return arr.copy()
    half = w // 2
    extended = np.concatenate([arr[-half:], arr, arr[:half]])
    return pd.Series(extended).rolling(w, center=True, min_periods=w).mean().to_numpy()[half:half + len(arr)]


def to_daily(df, time_col="time", sum_cols=()):
    """Sub-daily -> daily: mean for every numeric column, sum (min_count=1) for ``sum_cols``.

    Same rule as Module 1 (accumulation variables are summed). Returns a frame with a
    ``time`` column. ponytail: no 24-slot completeness check; Module 4's stricter hourly
    rule lives in the India example if a study needs it.
    """
    d = df.copy()
    d[time_col] = pd.to_datetime(d[time_col], errors="coerce")
    d = d.dropna(subset=[time_col]).set_index(time_col).sort_index()
    num = d.select_dtypes(include=[np.number])
    sums = [c for c in sum_cols if c in num.columns]
    out = num.drop(columns=sums).resample("D").mean()
    for c in sums:
        out[c] = num[c].resample("D").sum(min_count=1)
    out.index.name = "time"
    return out[list(num.columns)].reset_index()


def climatology(daily, features, time_col="time", min_valid_doys=300):
    """Return ``(profile, observed_doys)``: a 365-row DOY-mean profile, circularly interpolated.

    Rows with any missing feature are dropped first; the profile is rejected
    (``None``) when fewer than ``min_valid_doys`` DOYs are observed.
    """
    cols = list(features)
    if daily is None or daily.empty:
        return None, 0
    d = daily.copy()
    if "DOY365" not in d:
        d["DOY365"] = to_365_doy(d[time_col]).to_numpy()
    d = d.dropna(subset=["DOY365", *cols])
    d = d.loc[d["DOY365"].between(1, 365)].copy()
    if d.empty:
        return None, 0
    prof = d.groupby("DOY365", as_index=True)[cols].mean().reindex(range(1, 366))
    observed_doys = int(prof.dropna(subset=cols, how="any").shape[0])
    if observed_doys < min_valid_doys:
        return None, observed_doys
    # Circular interpolation, including a missing run that straddles New Year.
    pad = 40
    ext = pd.concat([prof.iloc[-pad:], prof, prof.iloc[:pad]], axis=0)
    ext = ext.interpolate(method="linear", limit_direction="both")
    prof = ext.iloc[pad:pad + 365].copy()
    prof.index = pd.Index(range(1, 366), name="DOY365")
    prof = prof.replace([np.inf, -np.inf], np.nan)
    if prof[cols].isna().any().any():
        return None, observed_doys
    return prof, observed_doys


def select_optimal_k(
    X, *, k_values=range(2, 9), min_cluster_size=None,
    min_cluster_size_floor=4, min_cluster_fraction=0.0,
    scale=True, random_state=42, n_init=10, max_iter=300,
):
    """Select K exclusively by an automatically detected inertia knee.

    The only candidate eligibility filter is the minimum cluster-size guard.
    No fallback K is selected when the knee is absent.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 4 or X.shape[1] < 1 or not np.isfinite(X).all():
        raise ValueError("X must be a finite two-dimensional matrix with at least four rows")
    if min_cluster_size is None:
        required_n = max(int(min_cluster_size_floor), int(math.ceil(float(min_cluster_fraction) * len(X))))
    else:
        required_n = max(int(min_cluster_size), int(min_cluster_size_floor), int(math.ceil(float(min_cluster_fraction) * len(X))))
    if required_n < 1:
        raise ValueError("The minimum cluster size must be positive")
    scaler = StandardScaler() if scale else None
    X_scaled = scaler.fit_transform(X) if scaler is not None else X.copy()
    rows = []
    distinct = np.unique(X_scaled, axis=0).shape[0]
    max_feasible = min(len(X_scaled) - 1, distinct)
    for k in sorted(set(int(v) for v in k_values)):
        row = {
            "k": k, "n_samples": int(len(X_scaled)),
            "smallest_cluster_n": np.nan,
            "min_cluster_size_required": int(required_n),
            "inertia": np.nan,
            "eligible_cluster_size": False,
            "rejection_reason": "",
        }
        if k < 2 or k > max_feasible:
            row["rejection_reason"] = "k infeasible for sample/distinct-row count"
            rows.append(row)
            continue
        try:
            model_k = KMeans(n_clusters=k, random_state=random_state, n_init=n_init, max_iter=max_iter)
            labels = model_k.fit_predict(X_scaled)
            counts = np.bincount(labels, minlength=k)
            row["inertia"] = float(model_k.inertia_)
            row["smallest_cluster_n"] = int(counts.min())
            row["eligible_cluster_size"] = bool(counts.min() >= required_n)
            if not row["eligible_cluster_size"]:
                row["rejection_reason"] = f"smallest cluster {counts.min()} < required {required_n}"
        except Exception as exc:
            row["rejection_reason"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    diagnostics = pd.DataFrame(rows)
    diagnostics["eligible_for_knee"] = (
        diagnostics["eligible_cluster_size"].fillna(False).astype(bool)
        & np.isfinite(pd.to_numeric(diagnostics["inertia"], errors="coerce"))
    )
    diagnostics["selected_k_by_knee"] = False
    diagnostics["knee_status"] = np.where(
        diagnostics["eligible_for_knee"], "eligible_not_selected", "not_eligible"
    )

    candidates = diagnostics.loc[diagnostics["eligible_for_knee"]].sort_values("k")
    result = {
        "selected_k": None, "diagnostics": diagnostics, "status": "no_knee_found",
        "message": "No defensible inertia knee was identified; no fallback K was used.",
        "model": None, "scaler": scaler, "X_scaled": X_scaled,
        "curve": None, "direction": None,
    }
    if len(candidates) < 3:
        result.update(
            status="insufficient_eligible_k",
            message=f"Only {len(candidates)} eligible K values; at least three are required.",
        )
        return result

    x = candidates["k"].to_numpy(dtype=int)
    y = candidates["inertia"].to_numpy(dtype=float)
    try:
        direction, curve = find_shape(x, y)
        locator = KneeLocator(x, y, curve=curve, direction=direction)
        result.update(curve=curve, direction=direction)
        knee = locator.knee
        if knee is None or int(knee) not in set(x.tolist()):
            result["message"] = "KneeLocator found no knee among eligible K values; no fallback K was used."
            return result
        selected_k = int(knee)
        final_model = KMeans(n_clusters=selected_k, random_state=random_state, n_init=n_init, max_iter=max_iter)
        final_model.fit(X_scaled)
        final_counts = np.bincount(final_model.labels_, minlength=selected_k)
        if int(final_counts.min()) < required_n:
            result.update(
                status="selected_k_failed_cluster_guard",
                message="The final refit failed the minimum cluster-size guard.",
            )
            return result
        diagnostics.loc[diagnostics["k"].eq(selected_k), "selected_k_by_knee"] = True
        diagnostics.loc[diagnostics["k"].eq(selected_k), "knee_status"] = "selected"
        result.update(
            selected_k=selected_k, status="ok",
            message=f"Selected K={selected_k} by inertia elbow ({curve}/{direction}).",
            model=final_model,
        )
    except Exception as exc:
        result.update(status="knee_detection_error", message=f"{type(exc).__name__}: {exc}")
    return result


def _linear_segments(labels):
    """Return linear DOY runs; the year seam is kept explicit for edge-segment tests."""
    lab = np.asarray(labels, dtype=int)
    if lab.size == 0:
        return []
    starts = np.r_[0, np.flatnonzero(lab[1:] != lab[:-1]) + 1]
    ends = np.r_[starts[1:], len(lab)]
    out = []
    for s, e in zip(starts, ends):
        idx = np.arange(int(s), int(e), dtype=int)
        out.append({"cluster_id": int(lab[s]), "indices": idx,
                    "start_doy": int(s + 1), "end_doy": int(e),
                    "duration_days": int(e - s)})
    return out


def _circular_raw_run_lengths(labels):
    """Raw K-Means run lengths, joining matching first/last IDs for volatility."""
    runs = _linear_segments(labels)
    if len(runs) > 1 and runs[0]["cluster_id"] == runs[-1]["cluster_id"]:
        lengths = [r["duration_days"] for r in runs[1:-1]]
        lengths.append(runs[0]["duration_days"] + runs[-1]["duration_days"])
        return lengths
    return [r["duration_days"] for r in runs]


def _dynamic_window(raw_labels):
    """W = clip(int(4 * median circular run length), 15, 31), forced odd."""
    run_lengths = _circular_raw_run_lengths(raw_labels)
    if not run_lengths:
        raise ValueError("Cannot infer adaptive window from an empty cluster sequence.")
    dynamic_window = max(15, min(31, int(np.median(run_lengths) * 4)))
    if dynamic_window % 2 == 0:
        dynamic_window += 1
    return int(dynamic_window), run_lengths


def segment_labels(raw_labels):
    """Adaptive circular membership smoothing, then merge every run with length <= W.

    W is calculated from the *raw* K-Means daily label sequence. Circular one-vs-rest
    membership means use this same W. A final segment is valid only when duration > W.
    Short runs are merged into one of their two neighbouring cluster IDs, choosing the
    neighbour with the greatest mean smoothed membership over the short run. Ties use
    the longer neighbouring run. The first and last runs are circular neighbours for
    consolidation but remain separate linear records (``is_first/last_linear_segment``).
    Label-only: works for any feature space.
    """
    raw = np.asarray(raw_labels, dtype=int)
    if raw.ndim != 1 or raw.size != 365:
        raise ValueError("Adaptive segmentation expects 365 labels.")

    dynamic_window, raw_run_lengths = _dynamic_window(raw)
    cluster_ids = np.sort(np.unique(raw))
    membership = np.vstack([
        circular_smooth((raw == cid).astype(float), dynamic_window)
        for cid in cluster_ids
    ]).T
    labels = cluster_ids[np.argmax(membership, axis=1)].astype(int)

    def _merge_short_once(current):
        runs = _linear_segments(current)
        if len(runs) <= 1:
            return current, False
        # If the same regime occupies both ends of the calendar, their combined
        # circular duration is tested as one segment.
        if runs[0]["cluster_id"] == runs[-1]["cluster_id"]:
            edge_len = runs[0]["duration_days"] + runs[-1]["duration_days"]
            if edge_len <= dynamic_window:
                edge_idx = np.r_[runs[0]["indices"], runs[-1]["indices"]]
                neighbour_runs = [r for r in (runs[1], runs[-2]) if r["cluster_id"] != runs[0]["cluster_id"]]
                candidate_ids = list(dict.fromkeys(r["cluster_id"] for r in neighbour_runs))
                if candidate_ids:
                    scores = {cid: float(np.mean(membership[edge_idx, np.where(cluster_ids == cid)[0][0]])) for cid in candidate_ids}
                    best = max(candidate_ids, key=lambda cid: (scores[cid], max((r["duration_days"] for r in neighbour_runs if r["cluster_id"] == cid), default=0)))
                    current[edge_idx] = int(best)
                    return current, True
        # Merge one short non-combined run per iteration, then recompute all runs.
        for i, run in enumerate(runs):
            is_joined_edge = (i == 0 or i == len(runs) - 1) and len(runs) > 1 and runs[0]["cluster_id"] == runs[-1]["cluster_id"]
            if is_joined_edge:
                continue
            if run["duration_days"] > dynamic_window:
                continue
            left = runs[(i - 1) % len(runs)]
            right = runs[(i + 1) % len(runs)]
            candidate_ids = list(dict.fromkeys([left["cluster_id"], right["cluster_id"]]))
            candidate_ids = [cid for cid in candidate_ids if cid != run["cluster_id"]]
            if not candidate_ids:
                continue
            idx = run["indices"]
            scores = {cid: float(np.mean(membership[idx, np.where(cluster_ids == cid)[0][0]])) for cid in candidate_ids}
            neighbour_length = {
                cid: max([r["duration_days"] for r in (left, right) if r["cluster_id"] == cid], default=0)
                for cid in candidate_ids
            }
            best = max(candidate_ids, key=lambda cid: (scores[cid], neighbour_length[cid]))
            current[idx] = int(best)
            return current, True
        return current, False

    # Each successful iteration removes at least one boundary; 365 is a defensive guard.
    merge_iterations = 0
    for _ in range(365):
        labels, changed = _merge_short_once(labels.copy())
        if not changed:
            break
        merge_iterations += 1
    final_runs = _linear_segments(labels)
    edge_joined = len(final_runs) > 1 and final_runs[0]["cluster_id"] == final_runs[-1]["cluster_id"]
    short_final = []
    for i, run in enumerate(final_runs):
        if edge_joined and i in (0, len(final_runs) - 1):
            continue
        if run["duration_days"] <= dynamic_window:
            short_final.append(run["duration_days"])
    if edge_joined:
        edge_duration = final_runs[0]["duration_days"] + final_runs[-1]["duration_days"]
        if edge_duration <= dynamic_window:
            short_final.append(edge_duration)
    if short_final:
        raise RuntimeError(f"Adaptive segmentation could not consolidate all short runs <= {dynamic_window} days: {short_final}")

    segments = [
        {**run,
         "is_first_linear_segment": bool(run is final_runs[0]),
         "is_last_linear_segment": bool(run is final_runs[-1])}
        for run in final_runs
    ]
    return {
        "labels": labels,
        "raw_labels": raw,
        "membership": membership,
        "segments": segments,
        "dynamic_window_days": int(dynamic_window),
        "raw_run_lengths": [int(v) for v in raw_run_lengths],
        "merge_iterations": int(merge_iterations),
        "chronological_segment_count": int(len(final_runs) - int(edge_joined)),
    }


def discover(profile, features=None, *, max_k=8, smooth_days=7, min_cluster_size=4):
    """Discover chronological seasons in a 365-row profile with no calendar reference.

    1. ``circular_smooth`` each feature over ``smooth_days`` (clustering input only);
    2. ``select_optimal_k`` (StandardScaler + KMeans, inertia knee over k=2..max_k);
    3. ``segment_labels`` on the selected model's labels.

    Each segment gains ``median_<f>``, ``mean_<f>`` and ``sum_<f>`` from the *unsmoothed*
    profile. Returns a dict; ``status != "ok"`` means no defensible k (no fallback).
    """
    if profile is None:
        raise ValueError("profile is None: climatology() found too few observed days of year "
                         "(fewer than min_valid_doys); check the time column and data coverage.")
    features = list(features) if features is not None else list(profile.select_dtypes(include=[np.number]).columns)
    raw = profile[features].to_numpy(dtype=float)
    if raw.shape[0] != 365 or not np.isfinite(raw).all():
        raise ValueError("discover() expects a finite 365-row profile (see climatology()).")
    smoothed = np.column_stack([circular_smooth(raw[:, j], smooth_days) for j in range(raw.shape[1])])
    selection = select_optimal_k(
        smoothed, k_values=range(2, min(int(max_k), 8) + 1),
        min_cluster_size=int(min_cluster_size), min_cluster_size_floor=int(min_cluster_size),
        min_cluster_fraction=0.0, scale=True, random_state=42, n_init=10, max_iter=300,
    )
    out = {"status": selection["status"], "message": selection["message"], "k": selection["selected_k"],
           "features": features, "k_diagnostics": selection["diagnostics"],
           "model": selection["model"], "scaler": selection["scaler"]}
    if selection["selected_k"] is None:
        return out
    raw_labels = np.asarray(selection["model"].labels_, dtype=int)
    seg = segment_labels(raw_labels)
    for s in seg["segments"]:
        for j, f in enumerate(features):
            v = raw[s["indices"], j]
            s[f"median_{f}"], s[f"mean_{f}"], s[f"sum_{f}"] = float(np.median(v)), float(np.mean(v)), float(np.sum(v))
    out.update(seg)
    return out
