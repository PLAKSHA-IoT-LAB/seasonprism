#!/usr/bin/env python3
"""MODULE 2 — FFT CLUSTERS VERSUS ELEVATION ZONES
Purpose: compare the three Temp+Rain FFT hydroclimatic clusters with elevation-defined physiographic zones.
Inputs: Module 0 combined FFT TSV, location metadata including elevation, and India boundary GeoJSON.
Outputs: cluster/elevation comparison figure and merged location-level comparison CSV.
Method: use four Temp+Rain amplitudes and eight sine/cosine phase features; standardize all 12 features; Ward hierarchical clustering with fixed k=3; compare matched locations and calculate adjusted Rand agreement. Elevation classes are <300 m, 300–1200 m inclusive, and >1200 m.
Execution/dependency: hard dependency on Module 0's combined TSV; can run as soon as Module 0 completes.

SOURCE MODULE DESCRIPTION
-------------------------
Pan-India hydroclimatic FFT clusters versus elevation-defined zones.

This module consumes the combined TSV written by
parallel_panindia_fft_features_0.py. It does NOT reopen or reprocess the
hourly location CSVs.

Clustering
----------
* Fixed k=3; there is no k-sweep or automatic model-selection step.
* Temp + Rain FFT amplitudes at 182 and 365 days are used as four features.
* The corresponding four phase values (radians) are represented by sin/cos,
  yielding eight phase features. The full matrix therefore has 12 columns.
* All 12 columns are StandardScaler-standardised, followed by Euclidean Ward
  hierarchical clustering (SciPy linkage + fcluster, maxclust=3).
* Dew-point FFT fields are deliberately ignored.

Comparison
----------
* The right panel uses elevation bins: <300 m, 300-1200 m, and >1200 m.
* Both map panels and the ARI use exactly the same matched, valid location set.
* The FFT table is tab-separated, despite its .csv filename, as specified by
  the FFT extraction script's output contract.
* FFT status is not used as a blanket exclusion criterion: the upstream
  extractor can mark a row partial because dew point is incomplete even when
  every Temp + Rain feature needed here is present. Required feature values
  themselves determine eligibility.
"""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

WORKSPACE = Path(os.environ.get("CLIMATOLOGY_WORKSPACE", "/home/administrator/pg_era5_workspace"))
DEFAULT_FFT = WORKSPACE / "new_run" / "module_0_fft" / "fft_features_all_locations.csv"
DEFAULT_METADATA = WORKSPACE / "pan_india_locations.csv"
DEFAULT_GEOJSON = WORKSPACE / "india-composite.geojson"
DEFAULT_OUT = WORKSPACE / "new_run" / "module_2_elevation"

K_CLUSTERS = 3
FIGURE_NAME = "fig1_zones_clustering_vs_topography.png"
MERGED_NAME = "fig1_zones_temp_rain.csv"

AMP_COLS = [
    "temp_amplitude_182",
    "temp_amplitude_365",
    "rain_amplitude_182",
    "rain_amplitude_365",
]
PHASE_COLS = [
    "temp_phase_182",
    "temp_phase_365",
    "rain_phase_182",
    "rain_phase_365",
]
REQUIRED_FFT_COLS = ["name"] + AMP_COLS + PHASE_COLS

ELEVATION_LABELS = [
    "Coastal Plains (<300m)",
    "Deccan Plateau (300-1200m)",
    "Extreme Mountains (>1200m)",
]
ZONE_COLORS = ["skyblue", "darkblue", "black"]


def log(message: str) -> None:
    print(message, flush=True)


def normalise_key(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).strip()).casefold()


def read_fft_table(path: Path) -> pd.DataFrame:
    """Read the upstream combined TSV and enforce its documented schema."""
    # The upstream script calls this a .csv but explicitly writes sep='\\t'.
    table = pd.read_csv(path, sep="\t", low_memory=False)
    if len(table.columns) == 1:
        raise ValueError(
            f"{path} was read as one column. The FFT extractor's contract is "
            "tab-separated; confirm that this is the combined output from "
            "parallel_panindia_fft_features_0.py, not a comma-separated export."
        )
    missing = [column for column in REQUIRED_FFT_COLS if column not in table.columns]
    if missing:
        raise KeyError(
            f"FFT table is missing required Temp + Rain fields: {missing}. "
            f"Available columns: {list(table.columns)}"
        )
    if table["name"].isna().any():
        raise ValueError("FFT table contains blank/null location names")
    table = table.copy()
    table["name"] = table["name"].astype(str).str.strip()
    table["_key"] = table["name"].map(normalise_key)
    if table["_key"].eq("").any():
        raise ValueError("FFT table contains blank location keys")
    if table["_key"].duplicated().any():
        duplicated = table.loc[table["_key"].duplicated(False), "name"].tolist()
        raise ValueError(
            "FFT table has duplicate location keys; refusing ambiguous join: "
            f"{duplicated[:20]}"
        )
    for column in AMP_COLS + PHASE_COLS:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    return table


def read_metadata(path: Path) -> pd.DataFrame:
    metadata = pd.read_csv(path)
    required = ["name", "lat", "long", "elevation"]
    missing = [column for column in required if column not in metadata.columns]
    if missing:
        raise KeyError(
            f"Metadata is missing required columns {missing}; "
            f"available={list(metadata.columns)}"
        )
    metadata = metadata[required].copy()
    if metadata["name"].isna().any():
        raise ValueError("Metadata contains blank/null location names")
    metadata["name"] = metadata["name"].astype(str).str.strip()
    metadata["_key"] = metadata["name"].map(normalise_key)
    if metadata["_key"].eq("").any():
        raise ValueError("Metadata contains blank location keys")
    if metadata["_key"].duplicated().any():
        duplicated = metadata.loc[metadata["_key"].duplicated(False), "name"].tolist()
        raise ValueError(
            "Metadata has duplicate location keys; refusing ambiguous join: "
            f"{duplicated[:20]}"
        )
    for column in ("lat", "long", "elevation"):
        metadata[column] = pd.to_numeric(metadata[column], errors="coerce")
    return metadata


def add_phase_coordinates(table: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Convert each FFT phase in radians to circular sin/cos coordinates."""
    result = table.copy()
    feature_cols = list(AMP_COLS)
    for column in PHASE_COLS:
        sin_col = f"{column}_sin"
        cos_col = f"{column}_cos"
        result[sin_col] = np.sin(result[column])
        result[cos_col] = np.cos(result[column])
        feature_cols.extend([sin_col, cos_col])
    return result, feature_cols


def assign_elevation_zones(elevation: pd.Series) -> pd.Series:
    """Apply the stated strict thresholds: <300, 300-1200 inclusive, >1200."""
    values = pd.to_numeric(elevation, errors="coerce")
    conditions = [
        values < 300.0,
        values.between(300.0, 1200.0, inclusive="both"),
        values > 1200.0,
    ]
    return pd.Series(
        np.select(conditions, ELEVATION_LABELS, default=None),
        index=elevation.index,
        dtype="object",
    )


def plot_comparison(
    data: pd.DataFrame,
    boundary: gpd.GeoDataFrame,
    cluster_colours: dict[int, str],
    ari: float,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(20, 11))
    for ax in axes:
        boundary.plot(
            ax=ax,
            color="#f0f0f0",
            edgecolor="black",
            linewidth=0.6,
            zorder=1,
        )
        ax.set_xlim(66, 98.5)
        ax.set_ylim(6, 37.5)
        ax.axis("off")

    # Left: cluster IDs are retained from fcluster; colours are ordered by
    # mean elevation for a readable low-to-high visual correspondence.
    for cluster_id in sorted(cluster_colours, key=lambda value: value):
        subset = data[data["Cluster"].eq(cluster_id)]
        mean_elevation = subset["elevation"].mean()
        axes[0].scatter(
            subset["long"],
            subset["lat"],
            color=cluster_colours[cluster_id],
            s=24,
            edgecolor="white",
            linewidths=0.3,
            zorder=3,
            label=(
                f"Cluster {cluster_id}: mean elev {mean_elevation:.0f} m "
                f"({len(subset)})"
            ),
        )
    axes[0].set_title(
        f"Hierarchical clustering on Temp + Rain FFT features (Ward, k={K_CLUSTERS})",
        fontsize=16,
        fontweight="bold",
    )
    axes[0].legend(loc="lower right", fontsize=11, markerscale=1.8, framealpha=0.95)

    # Right: elevation classes use exactly the same rows as the cluster map.
    for zone, colour in zip(ELEVATION_LABELS, ZONE_COLORS):
        subset = data[data["Elevation_Zone"].eq(zone)]
        axes[1].scatter(
            subset["long"],
            subset["lat"],
            color=colour,
            s=24,
            edgecolor="white",
            linewidths=0.3,
            zorder=3,
            label=f"{zone} ({len(subset)})",
        )
    axes[1].set_title(
        "Preliminary manually classified zones (elevation)",
        fontsize=16,
        fontweight="bold",
    )
    axes[1].legend(loc="lower right", fontsize=11, markerscale=1.8, framealpha=0.95)

    fig.suptitle(
        "Pan-India hydroclimatic zones vs topography  |  "
        f"Adjusted Rand Index = {ari:.2f}",
        fontsize=18,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fft-file", type=Path, default=DEFAULT_FFT,
                        help="Combined TSV generated by parallel_panindia_fft_features_0.py")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--geojson", type=Path, default=DEFAULT_GEOJSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    started = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for path in (args.fft_file, args.metadata, args.geojson):
        if not path.is_file():
            raise FileNotFoundError(path)

    log("=" * 88)
    log("PAN-INDIA FFT HYDROCLIMATIC CLUSTERS vs ELEVATION ZONES")
    log(f"FFT feature table      : {args.fft_file}")
    log(f"Location metadata      : {args.metadata}")
    log(f"India boundary         : {args.geojson}")
    log(f"Output directory       : {args.out_dir}")
    log("Feature space          : Temp + Rain FFT amplitudes + circular phases (12D)")
    log("Clustering             : StandardScaler / Euclidean Ward / fixed k=3")
    log("K selection            : fixed by design; no k-sweep")

    fft = read_fft_table(args.fft_file)
    metadata = read_metadata(args.metadata)

    fft_keys = set(fft["_key"])
    metadata_keys = set(metadata["_key"])
    unmatched_fft = fft.loc[~fft["_key"].isin(metadata_keys), ["name"]].copy()
    unmatched_metadata = metadata.loc[
        ~metadata["_key"].isin(fft_keys), ["name", "lat", "long", "elevation"]
    ].copy()
    unmatched_fft.to_csv(args.out_dir / "fig1_unmatched_fft_locations.csv", index=False)
    unmatched_metadata.to_csv(
        args.out_dir / "fig1_unmatched_metadata_locations.csv", index=False
    )

    log(f"FFT rows               : {len(fft):,}")
    log(f"Metadata locations     : {len(metadata):,}")
    log(f"One-to-one name matches: {len(metadata_keys & fft_keys):,}")
    log(f"Metadata without FFT   : {len(unmatched_metadata):,}")
    log(f"FFT names without meta : {len(unmatched_fft):,}")

    # Inner join by normalised name, never by row position. Metadata is the
    # authoritative source of coordinates and elevation.
    joined = metadata.merge(
        fft.drop(columns=["name"]),
        on="_key",
        how="inner",
        validate="one_to_one",
        suffixes=("", "_fft"),
    )

    joined, feature_cols = add_phase_coordinates(joined)
    numeric_features = joined[feature_cols].to_numpy(dtype=float)
    finite_features = np.isfinite(numeric_features).all(axis=1)
    finite_spatial = np.isfinite(
        joined[["lat", "long", "elevation"]].to_numpy(dtype=float)
    ).all(axis=1)
    keep = finite_features & finite_spatial

    exclusions = joined.loc[~keep, ["name", "lat", "long", "elevation"]].copy()
    exclusions["missing_or_nonfinite_required_fft_features"] = ~finite_features[~keep]
    exclusions["invalid_coordinate_or_elevation"] = ~finite_spatial[~keep]
    exclusions.to_csv(args.out_dir / "fig1_fft_feature_exclusions.csv", index=False)

    data = joined.loc[keep].copy().reset_index(drop=True)
    if len(data) < K_CLUSTERS:
        raise RuntimeError(
            f"Only {len(data)} matched locations have complete Temp + Rain FFT "
            f"features and valid coordinates/elevation; fixed k={K_CLUSTERS} cannot run."
        )

    # Elevation classes have explicit boundary semantics: 300 and 1200 m are
    # in the middle class, while only values strictly above 1200 m are mountains.
    data["Elevation_Zone"] = assign_elevation_zones(data["elevation"])
    if data["Elevation_Zone"].isna().any():
        raise ValueError("Some locations could not be assigned an elevation zone")

    # The FFT phase is supplied in radians by the upstream extraction script.
    X = data[feature_cols].to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    if not np.isfinite(X_scaled).all():
        raise ValueError("Standardised FFT feature matrix contains non-finite values")

    ward_linkage = linkage(X_scaled, method="ward", metric="euclidean")
    data["Cluster"] = fcluster(
        ward_linkage, t=K_CLUSTERS, criterion="maxclust"
    ).astype(int)
    actual_clusters = sorted(data["Cluster"].unique().tolist())
    if len(actual_clusters) != K_CLUSTERS:
        raise RuntimeError(
            f"SciPy fcluster(maxclust={K_CLUSTERS}) returned {len(actual_clusters)} "
            f"clusters ({actual_clusters}); exactly k={K_CLUSTERS} was requested. "
            "No alternative k or post-hoc relabelling was applied."
        )

    data["Cluster_mean_elevation_m"] = data.groupby("Cluster")["elevation"].transform("mean")
    cluster_rank = (
        data.groupby("Cluster")["elevation"].mean().sort_values().index.astype(int).tolist()
    )
    cluster_colours = {
        cluster_id: ZONE_COLORS[index]
        for index, cluster_id in enumerate(cluster_rank)
    }
    ari = float(
        adjusted_rand_score(data["Elevation_Zone"].astype(str), data["Cluster"])
    )

    # Store exactly what was clustered, including the circular phase features.
    data["temperature_amplitude_182"] = data["temp_amplitude_182"]
    data["temperature_amplitude_365"] = data["temp_amplitude_365"]
    data["rainfall_amplitude_182"] = data["rain_amplitude_182"]
    data["rainfall_amplitude_365"] = data["rain_amplitude_365"]
    for column in feature_cols:
        data[f"scaled_{column}"] = X_scaled[:, feature_cols.index(column)]

    merged_path = args.out_dir / MERGED_NAME
    data.to_csv(merged_path, index=False)

    cluster_summary = (
        data.groupby("Cluster", as_index=False)
        .agg(
            n_locations=("name", "size"),
            mean_elevation_m=("elevation", "mean"),
            median_elevation_m=("elevation", "median"),
            mean_temp_amplitude_182=("temp_amplitude_182", "mean"),
            mean_temp_amplitude_365=("temp_amplitude_365", "mean"),
            mean_rain_amplitude_182=("rain_amplitude_182", "mean"),
            mean_rain_amplitude_365=("rain_amplitude_365", "mean"),
        )
    )
    cluster_summary.to_csv(args.out_dir / "fig1_ward_fft_cluster_summary.csv", index=False)
    pd.crosstab(data["Cluster"], data["Elevation_Zone"]).to_csv(
        args.out_dir / "fig1_cluster_vs_elevation_crosstab.csv"
    )

    # A single common cohort is used for both panels and the ARI. Therefore,
    # the two panel legend counts must each sum to exactly len(data).
    boundary = gpd.read_file(args.geojson)
    if boundary.empty:
        raise ValueError(f"India boundary file is empty: {args.geojson}")
    if boundary.crs is not None and boundary.crs.to_epsg() != 4326:
        boundary = boundary.to_crs("EPSG:4326")

    figure_path = args.out_dir / FIGURE_NAME
    plot_comparison(data, boundary, cluster_colours, ari, figure_path)

    cluster_counts = data["Cluster"].value_counts().sort_index().to_dict()
    elevation_counts = data["Elevation_Zone"].value_counts().reindex(
        ELEVATION_LABELS, fill_value=0
    ).to_dict()
    log("\n[CLUSTER COUNTS]")
    log(pd.Series(cluster_counts, name="locations").to_string())
    log("\n[ELEVATION-ZONE COUNTS]")
    log(pd.Series(elevation_counts, name="locations").to_string())
    log(f"\nMatched, complete plotting cohort : {len(data):,}")
    log(f"Adjusted Rand Index               : {ari:.4f}")
    log(f"Figure                            : {figure_path}")
    log(f"Joined feature table              : {merged_path}")
    log(f"Cluster summary                   : {args.out_dir / 'fig1_ward_fft_cluster_summary.csv'}")
    log(f"Excluded matched rows             : {len(exclusions):,}")
    log(f"Elapsed                           : {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)