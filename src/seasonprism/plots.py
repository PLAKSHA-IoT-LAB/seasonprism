"""Figures from seasonprism results. Optional: ``pip install seasonprism[plots]`` (matplotlib).

Each function takes the package's own outputs, draws them and returns the matplotlib Figure;
nothing here computes a result of its own.

    prof, _ = climatology(daily, cols); fit = discover(prof, cols)
    plot_steps(daily, prof, fit).savefig("how_it_works.png")   # data -> average year -> groups -> seasons
    plot_seasons(prof, fit, names={2: "Monsoon"})               # average year, seasons shaded, months
    plot_seasons(prof, fit, boundaries=info["boundaries"])      # any cycle: years / months / days / hours
    plot_stripes({2023: fit23, 2024: fit24})                   # one row of seasons per year (or variable set)
    plot_correlogram({"temperature": curve}, threshold=thr)    # spatial.correlogram output
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cycles import cycle_ticks
from .seasons import to_365_doy
from .spatial import critical_radius

# validated categorical order (8 slots); colour always comes with a text label on the figure
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTE = "#10131a", "#5a6070"
MONTHS = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
MNAMES = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("seasonprism plots need matplotlib: pip install seasonprism[plots]") from exc
    return plt


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTE)
    ax.tick_params(colors=MUTE, labelsize=8)


def _xaxis(ax, boundaries=None):
    """Months on the calendar route; real time (yr/mo/d/h after the boundary) on the cycle route."""
    ax.set_xlim(1, 366)
    if boundaries is None:
        ax.set_xticks(MONTHS, MNAMES)
    else:
        t = cycle_ticks(boundaries)
        ax.set_xticks(t.slot, t.label)


def _colors(fit, colors=None):
    ids = sorted({s["cluster_id"] for s in fit["segments"]})
    out = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(ids)}
    out.update(colors or {})
    return out


def _names(fit, names=None):
    ids = sorted({s["cluster_id"] for s in fit["segments"]})
    out = {c: "ABCDEFGH"[i % 8] for i, c in enumerate(ids)}
    out.update(names or {})
    return out


def _shade(ax, fit, colors, names, label=True):
    """Seasons as shaded bands; one label per chronological season (the two calendar-edge pieces share one)."""
    segs = fit["segments"]
    joined = len(segs) > 1 and segs[0]["cluster_id"] == segs[-1]["cluster_id"]
    # labels of short seasons would collide: then alternate them between two heights
    stagger = any(s["end_doy"] - s["start_doy"] < 60 for s in segs)
    n = 0
    for i, s in enumerate(segs):
        ax.axvspan(s["start_doy"] - 0.5, s["end_doy"] + 0.5, color=colors[s["cluster_id"]], alpha=0.22, lw=0)
        if label and not (joined and i == len(segs) - 1):
            ax.text((s["start_doy"] + s["end_doy"]) / 2, 1.02 + 0.13 * (n % 2 if stagger else 0), names[s["cluster_id"]],
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=INK)
            n += 1
    return stagger


def plot_steps(daily, profile, fit, features=None, *, time_col="time", boundaries=None, steps=(0, 1, 2, 3),
               colors=None, names=None, sample=6000, seed=1):
    """How the method works, one column per step and one row per variable:
    1 the data by day of year (or slot), 2 the average year, 3 the k weather types, 4 the seasons."""
    plt = _plt()
    features = list(features or fit["features"])
    colors, names = _colors(fit, colors), _names(fit, names)
    d = daily.copy()
    if "DOY365" not in d:
        d["DOY365"] = to_365_doy(d[time_col]).to_numpy()
    d = d.dropna(subset=["DOY365"])
    if len(d) > sample:
        d = d.sample(sample, random_state=seed)
    x = profile.index.to_numpy()
    raw = np.asarray(fit.get("raw_labels", fit["model"].labels_))
    titles = ["1  data", "2  average", f"3  {fit['k']} weather types", f"4  {fit.get('chronological_segment_count', '')} seasons"]
    fig, axes = plt.subplots(len(features), len(steps), figsize=(2.6 * len(steps), 1.7 * len(features) + 0.5),
                             sharex=True, squeeze=False)
    stagger = False
    for r, f in enumerate(features):
        for c, step in enumerate(steps):
            ax = axes[r, c]
            _style(ax)
            if step == 0:
                ax.scatter(d["DOY365"], d[f], s=1.2, color=MUTE, alpha=0.35, lw=0)
            elif step == 2:
                for cid in sorted(set(raw)):
                    k = raw == cid
                    ax.scatter(x[k], profile[f].to_numpy()[k], s=4, color=colors.get(cid, MUTE), lw=0)
            else:
                ax.plot(x, profile[f], color=INK, lw=1.2)
                if step == 3:
                    stagger = _shade(ax, fit, colors, names, label=(r == 0))
            if r == 0:
                pad = (26 if stagger else 14) if step == 3 else 4
                ax.set_title(titles[step], fontsize=9, color=INK, loc="left", pad=pad)
            if c == 0:
                ax.set_ylabel(f, fontsize=8, color=MUTE)
            _xaxis(ax, boundaries)
    fig.tight_layout()
    return fig


def plot_seasons(profile, fit, features=None, *, boundaries=None, colors=None, names=None, ax=None):
    """The average year (or cycle) of each variable with the discovered seasons shaded and labelled.
    ``boundaries`` (from ``prepare_cycle``) gives a real-time axis; ``names`` maps cluster id to a label."""
    plt = _plt()
    features = list(features or fit["features"])
    colors, names = _colors(fit, colors), _names(fit, names)
    if ax is None:
        fig, axes = plt.subplots(len(features), 1, figsize=(7.2, 1.6 * len(features) + 0.6), sharex=True, squeeze=False)
        axes = axes[:, 0]
    else:
        axes, fig = np.atleast_1d(ax), np.atleast_1d(ax)[0].figure
    for i, (a, f) in enumerate(zip(axes, features)):
        _style(a)
        _shade(a, fit, colors, names, label=(i == 0))
        a.plot(profile.index, profile[f], color=INK, lw=1.3)
        a.set_ylabel(f, fontsize=8, color=MUTE)
        _xaxis(a, boundaries)
    fig.tight_layout()
    return fig


def plot_stripes(rows, *, boundaries=None, colors=None):
    """One row of seasons per entry of ``rows`` ({label: fit from discover, or 365 cluster labels}),
    e.g. one row per year or per variable set. Colours follow cluster ids within a row."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(rows) + 0.8))
    _style(ax)
    for y, (label, row) in enumerate(rows.items()):
        lab = np.asarray(row["labels"] if isinstance(row, dict) else row)
        ids = sorted(set(lab.tolist()))
        col = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(ids)}
        col.update(colors or {})
        starts = np.r_[0, np.flatnonzero(lab[1:] != lab[:-1]) + 1]
        ends = np.r_[starts[1:], len(lab)]
        for s, e in zip(starts, ends):
            ax.barh(y, e - s, left=s + 0.5, height=0.8, color=col[lab[s]], lw=0)
    ax.set_yticks(range(len(rows)), [str(k) for k in rows])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    _xaxis(ax, boundaries)
    fig.tight_layout()
    return fig


def plot_correlogram(curves, threshold=None, *, ax=None):
    """``spatial.correlogram`` output for one or more variables ({name: curve}); with ``threshold``
    the null line and each variable's critical radius are marked."""
    plt = _plt()
    fig, ax = (plt.subplots(figsize=(5.6, 3.4)) if ax is None else (ax.figure, ax))
    _style(ax)
    for i, (name, c) in enumerate(curves.items()):
        col = PALETTE[i % len(PALETTE)]
        ax.plot(c["radius_km"], c["mean"], color=col, lw=2)
        label = name
        if threshold is not None:
            r = critical_radius(c, threshold)
            if np.isfinite(r):
                ax.plot([r], [threshold], "o", color=col, ms=5, mec="white")
                label = f"{name}: {r:.0f} km"
        ax.text(c["radius_km"].iloc[-1], c["mean"].iloc[-1], "  " + label, color=INK, fontsize=8, va="center")
    if threshold is not None:
        ax.axhline(threshold, color=MUTE, ls="--", lw=0.8)
    ax.set_xlabel("distance between two places (km)", fontsize=8, color=MUTE)
    ax.set_ylabel("dCor of their detrended years", fontsize=8, color=MUTE)
    fig.tight_layout()
    return fig


__all__ = ["plot_steps", "plot_seasons", "plot_stripes", "plot_correlogram", "PALETTE"]
