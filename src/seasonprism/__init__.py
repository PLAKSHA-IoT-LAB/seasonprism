"""seasonprism: reference-free seasonality discovery and trend study for any multivariate daily series,
folded on the calendar year or on any other cycle (see cycles.py)."""
from .cycles import cycle_ticks, dominant_period, find_boundaries, fixed_boundaries, prepare_cycle, season_times, to_cycle_doy365
from .climate import circular_median, core_seasons, refresh_observed, wrap_diff
from .features import pairwise_dependence, rank_feature_spaces, score_feature_spaces, summarise_dependence
from .seasons import circular_phase_mask, circular_smooth, climatology, discover, segment_labels, select_optimal_k, to_365_doy, to_daily
from .spatial import correlogram, critical_radius, detrend, null_threshold, pairwise_dcor_vs_distance
from .spectral import amplitude_phase, fill_daily
from .plots import plot_correlogram, plot_seasons, plot_steps, plot_stripes
from .trends import analyze_trends, ar1_gls_trend_test

__version__ = "0.2.0"
